"""
Qdrant persistent local implementation of the VectorStore interface.
Stores high-dimensional vectors, chunk text, and metadata under storage/qdrant/
using Qdrant's embedded local mode (no Docker or external server required).
"""

from datetime import datetime, timezone
import json
import logging
from pathlib import Path
from typing import Any
from uuid import NAMESPACE_URL, uuid5

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchAny,
    MatchValue,
    PointStruct,
    VectorParams,
)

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
from app.vector_store.local_store import sanitize_collection_name

logger = logging.getLogger(__name__)

# Local Qdrant holds an exclusive file lock per storage folder; share one client per path.
_CLIENT_CACHE: dict[Path, QdrantClient] = {}


def _get_local_client(persist_dir: Path) -> QdrantClient:
    resolved = persist_dir.resolve()
    resolved.mkdir(parents=True, exist_ok=True)
    client = _CLIENT_CACHE.get(resolved)
    if client is None:
        client = QdrantClient(path=str(resolved))
        _CLIENT_CACHE[resolved] = client
    return client


def _point_id_for_chunk(chunk_id: str) -> str:
    """Derive a deterministic UUID5 string so Qdrant upserts are idempotent per chunk_id."""
    return str(uuid5(NAMESPACE_URL, f"rag-vector-visualiser:{chunk_id}"))


def _to_stored_record(payload: dict[str, Any], vector: list[float]) -> StoredVectorRecord:
    return StoredVectorRecord(
        chunk_id=str(payload["chunk_id"]),
        document_id=str(payload["document_id"]),
        filename=str(payload["filename"]),
        chunk_index=int(payload["chunk_index"]),
        heading=str(payload["heading"]),
        start_line=int(payload["start_line"]),
        end_line=int(payload["end_line"]),
        embedding_model=str(payload["embedding_model"]),
        chunking_strategy=str(payload["chunking_strategy"]),
        text=str(payload["text"]),
        vector=vector,
    )


class QdrantVectorStore(VectorStore):
    """Stores vector collections locally in embedded Qdrant (cosine distance)."""

    def __init__(self, persist_dir: Path | None = None):
        self.persist_dir = Path(persist_dir or settings.qdrant_dir).resolve()
        self._client = _get_local_client(self.persist_dir)
        self._meta_file = self.persist_dir / "_collections_meta.json"

    def _load_meta_map(self) -> dict[str, dict[str, Any]]:
        if not self._meta_file.exists():
            return {}
        try:
            data = json.loads(self._meta_file.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except (OSError, ValueError):
            return {}

    def _save_meta_map(self, data: dict[str, dict[str, Any]]) -> None:
        self._meta_file.parent.mkdir(parents=True, exist_ok=True)
        self._meta_file.write_text(json.dumps(data, indent=2), encoding="utf-8")

    def _exists(self, safe_name: str) -> bool:
        return self._client.collection_exists(collection_name=safe_name)

    def _require_exists(self, collection_name: str) -> str:
        safe_name = sanitize_collection_name(collection_name)
        if not self._exists(safe_name):
            raise CollectionNotFoundError(f"Collection '{safe_name}' not found.")
        return safe_name

    def _scroll_all(self, safe_name: str, with_vectors: bool = True) -> list[Any]:
        all_points: list[Any] = []
        offset = None
        while True:
            points, next_offset = self._client.scroll(
                collection_name=safe_name,
                limit=256,
                offset=offset,
                with_payload=True,
                with_vectors=with_vectors,
            )
            all_points.extend(points)
            if next_offset is None:
                break
            offset = next_offset
        return all_points

    def _build_metadata(self, safe_name: str) -> CollectionMetadata:
        meta_map = self._load_meta_map()
        info = meta_map.get(safe_name, {})
        points = self._scroll_all(safe_name, with_vectors=False)
        doc_ids = sorted(
            {
                str(p.payload["document_id"])
                for p in points
                if p.payload and "document_id" in p.payload
            }
        )
        embedding_model = str(info.get("embedding_model", ""))
        if not embedding_model and points and points[0].payload:
            embedding_model = str(points[0].payload.get("embedding_model", ""))
        dimensions = int(info.get("dimensions", 0))
        created_at = str(
            info.get("created_at", datetime.now(timezone.utc).isoformat())
        )
        return CollectionMetadata(
            collection_name=safe_name,
            embedding_model=embedding_model,
            dimensions=dimensions,
            vector_count=len(points),
            document_ids=doc_ids,
            created_at=created_at,
            vector_backend="qdrant",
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

        safe_name = sanitize_collection_name(collection_name)
        meta_map = self._load_meta_map()

        if self._exists(safe_name):
            info = meta_map.get(safe_name, {})
            existing_model = str(info.get("embedding_model", ""))
            existing_dims = int(info.get("dimensions", 0))
            if existing_model and existing_model != embedding_model:
                raise IncompatibleEmbeddingSpaceError(
                    f"Collection '{safe_name}' uses '{existing_model}', "
                    f"cannot mix with '{embedding_model}'."
                )
            if existing_dims and existing_dims != dimensions:
                raise IncompatibleEmbeddingSpaceError(
                    f"Collection '{safe_name}' has {existing_dims} dimensions, "
                    f"cannot mix with {dimensions} dimensions."
                )
        else:
            self._client.create_collection(
                collection_name=safe_name,
                vectors_config=VectorParams(
                    size=dimensions,
                    distance=Distance.COSINE,
                ),
            )
            meta_map[safe_name] = {
                "embedding_model": embedding_model,
                "dimensions": dimensions,
                "created_at": datetime.now(timezone.utc).isoformat(),
            }
            self._save_meta_map(meta_map)

        points = [
            PointStruct(
                id=_point_id_for_chunk(rec.chunk_id),
                vector=rec.vector,
                payload={
                    "chunk_id": rec.chunk_id,
                    "document_id": rec.document_id,
                    "filename": rec.filename,
                    "chunk_index": rec.chunk_index,
                    "heading": rec.heading,
                    "start_line": rec.start_line,
                    "end_line": rec.end_line,
                    "embedding_model": rec.embedding_model,
                    "chunking_strategy": rec.chunking_strategy,
                    "text": rec.text,
                },
            )
            for rec in records
        ]
        self._client.upsert(collection_name=safe_name, points=points)

        logger.info(
            "Upserted %d vectors into Qdrant collection '%s' (%s, %d dims)",
            len(records),
            safe_name,
            embedding_model,
            dimensions,
        )
        return self._build_metadata(safe_name)

    def get_collection_vectors(self, collection_name: str) -> list[StoredVectorRecord]:
        safe_name = self._require_exists(collection_name)
        points = self._scroll_all(safe_name, with_vectors=True)
        records: list[StoredVectorRecord] = []
        for p in points:
            if not p.payload or p.vector is None:
                continue
            raw_vec = p.vector
            vec = raw_vec.tolist() if hasattr(raw_vec, "tolist") else list(raw_vec)
            records.append(_to_stored_record(p.payload, vec))
        return records

    def query_vectors(
        self,
        collection_name: str,
        query_vector: list[float],
        top_k: int = 10,
        document_ids: list[str] | None = None,
    ) -> list[VectorSearchHit]:
        safe_name = self._require_exists(collection_name)
        info = self._load_meta_map().get(safe_name, {})
        expected_dim = int(info.get("dimensions", 0))
        if expected_dim and len(query_vector) != expected_dim:
            raise IncompatibleEmbeddingSpaceError(
                f"Query vector has {len(query_vector)} dimensions, "
                f"but collection '{safe_name}' expects {expected_dim}."
            )

        if top_k <= 0:
            return []

        query_filter: Filter | None = None
        if document_ids:
            if len(document_ids) == 1:
                query_filter = Filter(
                    must=[
                        FieldCondition(
                            key="document_id",
                            match=MatchValue(value=document_ids[0]),
                        )
                    ]
                )
            else:
                query_filter = Filter(
                    must=[
                        FieldCondition(
                            key="document_id",
                            match=MatchAny(any=list(document_ids)),
                        )
                    ]
                )

        response = self._client.query_points(
            collection_name=safe_name,
            query=query_vector,
            query_filter=query_filter,
            limit=top_k,
            with_payload=True,
            with_vectors=True,
        )

        hits: list[VectorSearchHit] = []
        for p in response.points:
            if not p.payload or p.vector is None:
                continue
            raw_vec = p.vector
            vec = raw_vec.tolist() if hasattr(raw_vec, "tolist") else list(raw_vec)
            hits.append(
                VectorSearchHit(
                    record=_to_stored_record(p.payload, vec),
                    similarity_score=float(p.score),
                )
            )
        return hits

    def list_collections(self) -> list[CollectionMetadata]:
        names = [c.name for c in self._client.get_collections().collections]
        collections = [self._build_metadata(name) for name in names]
        collections.sort(key=lambda c: c.created_at, reverse=True)
        return collections

    def get_collection(self, collection_name: str) -> CollectionMetadata:
        safe_name = self._require_exists(collection_name)
        return self._build_metadata(safe_name)

    def delete_collection(self, collection_name: str) -> None:
        safe_name = self._require_exists(collection_name)
        self._client.delete_collection(collection_name=safe_name)
        meta_map = self._load_meta_map()
        if safe_name in meta_map:
            del meta_map[safe_name]
            self._save_meta_map(meta_map)
        logger.info("Deleted Qdrant vector collection '%s'", safe_name)

    def delete_document_vectors(
        self, collection_name: str, document_id: str
    ) -> CollectionMetadata | None:
        safe_name = self._require_exists(collection_name)
        doc_filter = Filter(
            must=[
                FieldCondition(
                    key="document_id",
                    match=MatchValue(value=document_id),
                )
            ]
        )
        matched, _ = self._client.scroll(
            collection_name=safe_name,
            scroll_filter=doc_filter,
            limit=1,
            with_payload=False,
            with_vectors=False,
        )
        if not matched:
            raise DocumentNotInCollectionError(
                f"Document '{document_id}' not found in collection '{safe_name}'."
            )

        self._client.delete(
            collection_name=safe_name,
            points_selector=doc_filter,
        )
        remaining = self._scroll_all(safe_name, with_vectors=False)
        if not remaining:
            self.delete_collection(safe_name)
            return None

        logger.info(
            "Removed document '%s' from Qdrant collection '%s' (%d vectors remaining)",
            document_id,
            safe_name,
            len(remaining),
        )
        return self._build_metadata(safe_name)

    def rename_collection(
        self, collection_name: str, new_name: str
    ) -> CollectionMetadata:
        old_safe = self._require_exists(collection_name)
        new_safe = sanitize_collection_name(new_name)
        if new_safe == old_safe:
            return self._build_metadata(old_safe)
        if self._exists(new_safe):
            raise ValueError(f"Collection '{new_safe}' already exists.")

        meta_map = self._load_meta_map()
        old_info = meta_map.get(old_safe, {})
        records = self.get_collection_vectors(old_safe)
        if not records:
            raise ValueError(f"Cannot rename empty collection '{old_safe}'.")

        created = self.upsert_vectors(
            collection_name=new_safe,
            embedding_model=str(old_info.get("embedding_model", records[0].embedding_model)),
            records=records,
        )
        # Preserve original created_at timestamp
        meta_map = self._load_meta_map()
        if old_info.get("created_at") and new_safe in meta_map:
            meta_map[new_safe]["created_at"] = old_info["created_at"]
            self._save_meta_map(meta_map)
        self.delete_collection(old_safe)
        logger.info("Renamed Qdrant vector collection '%s' -> '%s'", old_safe, new_safe)
        return self._build_metadata(new_safe)
