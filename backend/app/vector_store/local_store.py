"""
Local file-backed NumPy implementation of the VectorStore interface.
Persists high-dimensional vectors (.npy) and chunk metadata (.json) under storage/vectors/.
"""

from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import re

import numpy as np

from app.config import settings
from app.models.embedding import CollectionMetadata
from app.vector_store.base import (
    CollectionNotFoundError,
    DocumentNotInCollectionError,
    IncompatibleEmbeddingSpaceError,
    StoredVectorRecord,
    VectorSearchHit,
    VectorStore,
)

logger = logging.getLogger(__name__)


def sanitize_collection_name(name: str) -> str:
    """Convert a collection name into a safe filesystem identifier."""
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", name.strip()).strip("_")
    if not cleaned:
        raise ValueError("Collection name cannot be empty.")
    return cleaned


class LocalNumpyVectorStore(VectorStore):
    """Stores vector collections locally using NumPy arrays and JSON metadata."""

    def __init__(self, vectors_dir: Path | None = None):
        self.vectors_dir = Path(vectors_dir or settings.vectors_dir).resolve()

    def _ensure_dir(self) -> None:
        self.vectors_dir.mkdir(parents=True, exist_ok=True)

    def _paths(self, collection_name: str) -> tuple[str, Path, Path]:
        safe_name = sanitize_collection_name(collection_name)
        return (
            safe_name,
            self.vectors_dir / f"{safe_name}.npy",
            self.vectors_dir / f"{safe_name}.json",
        )

    def upsert_vectors(
        self,
        collection_name: str,
        embedding_model: str,
        records: list[StoredVectorRecord],
    ) -> CollectionMetadata:
        if not records:
            raise ValueError("Cannot upsert an empty list of vector records.")

        dimensions = len(records[0].vector)
        if dimensions == 0:
            raise ValueError("Vectors must have non-zero dimensions.")

        for rec in records:
            if len(rec.vector) != dimensions:
                raise IncompatibleEmbeddingSpaceError(
                    f"Vector dimension mismatch for chunk '{rec.chunk_id}': "
                    f"expected {dimensions}, got {len(rec.vector)}."
                )

        safe_name, npy_path, meta_path = self._paths(collection_name)
        existing_by_id: dict[str, StoredVectorRecord] = {}
        created_at = datetime.now(timezone.utc).isoformat()

        if meta_path.exists() and npy_path.exists():
            payload = json.loads(meta_path.read_text(encoding="utf-8"))
            if payload["embedding_model"] != embedding_model:
                raise IncompatibleEmbeddingSpaceError(
                    f"Collection '{safe_name}' uses '{payload['embedding_model']}', "
                    f"cannot mix with '{embedding_model}'."
                )
            if payload["dimensions"] != dimensions:
                raise IncompatibleEmbeddingSpaceError(
                    f"Collection '{safe_name}' has {payload['dimensions']} dimensions, "
                    f"cannot mix with {dimensions} dimensions."
                )
            created_at = payload.get("created_at", created_at)
            matrix = np.load(npy_path)
            for idx, item in enumerate(payload["records"]):
                existing_by_id[item["chunk_id"]] = StoredVectorRecord(
                    **item, vector=matrix[idx].tolist()
                )

        for rec in records:
            existing_by_id[rec.chunk_id] = rec

        ordered = list(existing_by_id.values())
        new_matrix = np.array([r.vector for r in ordered], dtype=np.float32)

        self._ensure_dir()
        np.save(npy_path, new_matrix)

        doc_ids = sorted({r.document_id for r in ordered})
        metadata = CollectionMetadata(
            collection_name=safe_name,
            embedding_model=embedding_model,
            dimensions=dimensions,
            vector_count=len(ordered),
            document_ids=doc_ids,
            created_at=created_at,
        )

        serializable_records = [
            {
                "chunk_id": r.chunk_id,
                "document_id": r.document_id,
                "filename": r.filename,
                "chunk_index": r.chunk_index,
                "heading": r.heading,
                "start_line": r.start_line,
                "end_line": r.end_line,
                "embedding_model": r.embedding_model,
                "chunking_strategy": r.chunking_strategy,
                "text": r.text,
            }
            for r in ordered
        ]

        meta_path.write_text(
            json.dumps(
                {**metadata.model_dump(), "records": serializable_records},
                indent=2,
            ),
            encoding="utf-8",
        )
        logger.info(
            "Upserted %d vectors into collection '%s' (%s, %d dims)",
            len(records),
            safe_name,
            embedding_model,
            dimensions,
        )
        return metadata

    def get_collection_vectors(self, collection_name: str) -> list[StoredVectorRecord]:
        safe_name, npy_path, meta_path = self._paths(collection_name)
        if not meta_path.exists() or not npy_path.exists():
            raise CollectionNotFoundError(f"Collection '{safe_name}' not found.")

        payload = json.loads(meta_path.read_text(encoding="utf-8"))
        matrix = np.load(npy_path)
        return [
            StoredVectorRecord(**item, vector=matrix[idx].tolist())
            for idx, item in enumerate(payload["records"])
        ]

    def query_vectors(
        self,
        collection_name: str,
        query_vector: list[float],
        top_k: int = 10,
        document_ids: list[str] | None = None,
    ) -> list[VectorSearchHit]:
        safe_name, npy_path, meta_path = self._paths(collection_name)
        if not meta_path.exists() or not npy_path.exists():
            raise CollectionNotFoundError(f"Collection '{safe_name}' not found.")

        payload = json.loads(meta_path.read_text(encoding="utf-8"))
        expected_dim = payload["dimensions"]
        if len(query_vector) != expected_dim:
            raise IncompatibleEmbeddingSpaceError(
                f"Query vector has {len(query_vector)} dimensions, "
                f"but collection '{safe_name}' expects {expected_dim}."
            )

        matrix = np.load(npy_path).astype(np.float32)
        q = np.array(query_vector, dtype=np.float32)

        q_norm = np.linalg.norm(q)
        if q_norm == 0.0 or len(matrix) == 0:
            return []

        doc_norms = np.linalg.norm(matrix, axis=1)
        denom = doc_norms * q_norm
        # Avoid division by zero for any zero-norm stored vector
        scores = np.where(denom > 0, (matrix @ q) / denom, 0.0)

        allowed_docs = set(document_ids) if document_ids else None
        hits: list[VectorSearchHit] = []
        for idx in np.argsort(-scores):
            item = payload["records"][int(idx)]
            if allowed_docs is not None and item["document_id"] not in allowed_docs:
                continue
            hits.append(
                VectorSearchHit(
                    record=StoredVectorRecord(**item, vector=matrix[int(idx)].tolist()),
                    similarity_score=float(scores[int(idx)]),
                )
            )
            if len(hits) >= top_k:
                break

        return hits

    def list_collections(self) -> list[CollectionMetadata]:
        if not self.vectors_dir.exists():
            return []

        collections: list[CollectionMetadata] = []
        for meta_file in self.vectors_dir.glob("*.json"):
            payload = json.loads(meta_file.read_text(encoding="utf-8"))
            collections.append(
                CollectionMetadata(
                    collection_name=payload["collection_name"],
                    embedding_model=payload["embedding_model"],
                    dimensions=payload["dimensions"],
                    vector_count=payload["vector_count"],
                    document_ids=payload["document_ids"],
                    created_at=payload["created_at"],
                )
            )
        collections.sort(key=lambda c: c.created_at, reverse=True)
        return collections

    def get_collection(self, collection_name: str) -> CollectionMetadata:
        safe_name, _, meta_path = self._paths(collection_name)
        if not meta_path.exists():
            raise CollectionNotFoundError(f"Collection '{safe_name}' not found.")
        payload = json.loads(meta_path.read_text(encoding="utf-8"))
        return CollectionMetadata(
            collection_name=payload["collection_name"],
            embedding_model=payload["embedding_model"],
            dimensions=payload["dimensions"],
            vector_count=payload["vector_count"],
            document_ids=payload["document_ids"],
            created_at=payload["created_at"],
        )

    def delete_collection(self, collection_name: str) -> None:
        safe_name, npy_path, meta_path = self._paths(collection_name)
        if not meta_path.exists() and not npy_path.exists():
            raise CollectionNotFoundError(f"Collection '{safe_name}' not found.")
        if meta_path.exists():
            meta_path.unlink()
        if npy_path.exists():
            npy_path.unlink()
        logger.info("Deleted vector collection '%s'", safe_name)

    def delete_document_vectors(
        self, collection_name: str, document_id: str
    ) -> CollectionMetadata | None:
        safe_name, npy_path, meta_path = self._paths(collection_name)
        if not meta_path.exists() or not npy_path.exists():
            raise CollectionNotFoundError(f"Collection '{safe_name}' not found.")

        payload = json.loads(meta_path.read_text(encoding="utf-8"))
        matrix = np.load(npy_path)
        records = payload["records"]

        keep_indices = [
            idx for idx, rec in enumerate(records) if rec["document_id"] != document_id
        ]
        if len(keep_indices) == len(records):
            raise DocumentNotInCollectionError(
                f"Document '{document_id}' not found in collection '{safe_name}'."
            )

        if not keep_indices:
            self.delete_collection(safe_name)
            return None

        kept_records = [records[idx] for idx in keep_indices]
        kept_matrix = matrix[keep_indices]
        np.save(npy_path, kept_matrix)

        doc_ids = sorted({r["document_id"] for r in kept_records})
        metadata = CollectionMetadata(
            collection_name=payload["collection_name"],
            embedding_model=payload["embedding_model"],
            dimensions=payload["dimensions"],
            vector_count=len(kept_records),
            document_ids=doc_ids,
            created_at=payload["created_at"],
        )
        meta_path.write_text(
            json.dumps({**metadata.model_dump(), "records": kept_records}, indent=2),
            encoding="utf-8",
        )
        logger.info(
            "Removed document '%s' from collection '%s' (%d vectors remaining)",
            document_id,
            safe_name,
            len(kept_records),
        )
        return metadata

    def rename_collection(
        self, collection_name: str, new_name: str
    ) -> CollectionMetadata:
        old_safe, old_npy, old_meta = self._paths(collection_name)
        if not old_meta.exists() or not old_npy.exists():
            raise CollectionNotFoundError(f"Collection '{old_safe}' not found.")

        new_safe, new_npy, new_meta = self._paths(new_name)
        if new_safe == old_safe:
            return self.get_collection(old_safe)
        if new_meta.exists() or new_npy.exists():
            raise ValueError(f"Collection '{new_safe}' already exists.")

        payload = json.loads(old_meta.read_text(encoding="utf-8"))
        payload["collection_name"] = new_safe
        old_npy.rename(new_npy)
        old_meta.rename(new_meta)
        new_meta.write_text(json.dumps(payload, indent=2), encoding="utf-8")

        logger.info("Renamed vector collection '%s' -> '%s'", old_safe, new_safe)
        return CollectionMetadata(
            collection_name=new_safe,
            embedding_model=payload["embedding_model"],
            dimensions=payload["dimensions"],
            vector_count=payload["vector_count"],
            document_ids=payload["document_ids"],
            created_at=payload["created_at"],
        )
