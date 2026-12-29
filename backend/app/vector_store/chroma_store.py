"""
ChromaDB persistent local implementation of the VectorStore interface.
Stores high-dimensional vectors, chunk text, and metadata under storage/chroma/.
"""

from datetime import datetime, timezone
import logging
from pathlib import Path
from typing import Any

import chromadb
from chromadb.errors import NotFoundError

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


def _chroma_collection_name(collection_name: str) -> str:
    """Normalize a collection name to satisfy ChromaDB naming rules."""
    safe_name = sanitize_collection_name(collection_name)
    if len(safe_name) < 3:
        safe_name = f"col_{safe_name}"
    return safe_name[:512]


def _to_stored_record(
    chunk_id: str,
    text: str,
    metadata: dict[str, Any],
    vector: list[float],
) -> StoredVectorRecord:
    return StoredVectorRecord(
        chunk_id=chunk_id,
        document_id=str(metadata["document_id"]),
        filename=str(metadata["filename"]),
        chunk_index=int(metadata["chunk_index"]),
        heading=str(metadata["heading"]),
        start_line=int(metadata["start_line"]),
        end_line=int(metadata["end_line"]),
        embedding_model=str(metadata["embedding_model"]),
        chunking_strategy=str(metadata["chunking_strategy"]),
        text=text,
        vector=vector,
    )


class ChromaVectorStore(VectorStore):
    """Stores vector collections locally in an embedded ChromaDB database."""

    def __init__(self, persist_dir: Path | None = None):
        self.persist_dir = Path(persist_dir or settings.chroma_dir).resolve()
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(path=str(self.persist_dir))

    def _get_existing_collection(self, collection_name: str):
        safe_name = _chroma_collection_name(collection_name)
        try:
            return safe_name, self._client.get_collection(name=safe_name)
        except (NotFoundError, ValueError) as exc:
            raise CollectionNotFoundError(
                f"Collection '{safe_name}' not found."
            ) from exc

    def _build_metadata(self, col) -> CollectionMetadata:
        col_meta = col.metadata or {}
        existing = col.get(include=["metadatas"])
        raw_metadatas = existing.get("metadatas") or []
        doc_ids = sorted(
            {
                str(m["document_id"])
                for m in raw_metadatas
                if isinstance(m, dict) and "document_id" in m
            }
        )
        return CollectionMetadata(
            collection_name=col.name,
            embedding_model=str(col_meta.get("embedding_model", "")),
            dimensions=int(col_meta.get("dimensions", 0)),
            vector_count=len(raw_metadatas),
            document_ids=doc_ids,
            created_at=str(
                col_meta.get("created_at", datetime.now(timezone.utc).isoformat())
            ),
            vector_backend="chroma",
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

        safe_name = _chroma_collection_name(collection_name)
        created_at = datetime.now(timezone.utc).isoformat()

        try:
            col = self._client.get_collection(name=safe_name)
        except (NotFoundError, ValueError):
            col = self._client.create_collection(
                name=safe_name,
                metadata={
                    "hnsw:space": "cosine",
                    "hnsw:search_ef": settings.CHROMA_HNSW_SEARCH_EF,
                    "hnsw:construction_ef": settings.CHROMA_HNSW_CONSTRUCTION_EF,
                    "hnsw:M": settings.CHROMA_HNSW_M,
                    "embedding_model": embedding_model,
                    "dimensions": dimensions,
                    "created_at": created_at,
                },
            )
        else:
            col_meta = col.metadata or {}
            existing_model = str(col_meta.get("embedding_model", ""))
            existing_dims = int(col_meta.get("dimensions", 0))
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

        col.upsert(
            ids=[r.chunk_id for r in records],
            embeddings=[r.vector for r in records],
            documents=[r.text for r in records],
            metadatas=[
                {
                    "document_id": r.document_id,
                    "filename": r.filename,
                    "chunk_index": r.chunk_index,
                    "heading": r.heading,
                    "start_line": r.start_line,
                    "end_line": r.end_line,
                    "embedding_model": r.embedding_model,
                    "chunking_strategy": r.chunking_strategy,
                }
                for r in records
            ],
        )

        logger.info(
            "Upserted %d vectors into Chroma collection '%s' (%s, %d dims)",
            len(records),
            safe_name,
            embedding_model,
            dimensions,
        )
        return self._build_metadata(col)

    def get_collection_vectors(self, collection_name: str) -> list[StoredVectorRecord]:
        _, col = self._get_existing_collection(collection_name)
        data = col.get(include=["embeddings", "documents", "metadatas"])
        ids = data.get("ids") or []
        documents = data.get("documents") or []
        metadatas = data.get("metadatas") or []
        embeddings = data.get("embeddings")
        if embeddings is None:
            embeddings = []

        records: list[StoredVectorRecord] = []
        for idx, chunk_id in enumerate(ids):
            raw_vec = embeddings[idx]
            vec = raw_vec.tolist() if hasattr(raw_vec, "tolist") else list(raw_vec)
            text = documents[idx] if idx < len(documents) and documents[idx] is not None else ""
            meta = metadatas[idx] if idx < len(metadatas) and metadatas[idx] is not None else {}
            records.append(_to_stored_record(chunk_id, text, meta, vec))
        return records

    def query_vectors(
        self,
        collection_name: str,
        query_vector: list[float],
        top_k: int = 10,
        document_ids: list[str] | None = None,
    ) -> list[VectorSearchHit]:
        safe_name, col = self._get_existing_collection(collection_name)
        col_meta = col.metadata or {}
        expected_dim = int(col_meta.get("dimensions", 0))
        if expected_dim and len(query_vector) != expected_dim:
            raise IncompatibleEmbeddingSpaceError(
                f"Query vector has {len(query_vector)} dimensions, "
                f"but collection '{safe_name}' expects {expected_dim}."
            )

        total_count = col.count()
        if total_count == 0 or top_k <= 0:
            return []

        where: dict[str, Any] | None = None
        if document_ids:
            if len(document_ids) == 1:
                where = {"document_id": document_ids[0]}
            else:
                where = {"document_id": {"$in": list(document_ids)}}

        n_results = min(top_k, total_count)
        result = col.query(
            query_embeddings=[query_vector],
            n_results=n_results,
            where=where,
            include=["embeddings", "documents", "metadatas", "distances"],
        )

        ids = (result.get("ids") or [[]])[0]
        documents = (result.get("documents") or [[]])[0]
        metadatas = (result.get("metadatas") or [[]])[0]
        distances = (result.get("distances") or [[]])[0]
        raw_embeddings = result.get("embeddings")
        embeddings = raw_embeddings[0] if raw_embeddings is not None and len(raw_embeddings) > 0 else []

        hits: list[VectorSearchHit] = []
        for idx, chunk_id in enumerate(ids):
            raw_vec = embeddings[idx]
            vec = raw_vec.tolist() if hasattr(raw_vec, "tolist") else list(raw_vec)
            text = documents[idx] if idx < len(documents) and documents[idx] is not None else ""
            meta = metadatas[idx] if idx < len(metadatas) and metadatas[idx] is not None else {}
            distance = float(distances[idx]) if idx < len(distances) else 1.0
            similarity_score = 1.0 - distance
            hits.append(
                VectorSearchHit(
                    record=_to_stored_record(chunk_id, text, meta, vec),
                    similarity_score=similarity_score,
                )
            )
        return hits

    def list_collections(self) -> list[CollectionMetadata]:
        collections: list[CollectionMetadata] = []
        for item in self._client.list_collections():
            col = self._client.get_collection(name=item) if isinstance(item, str) else item
            collections.append(self._build_metadata(col))
        collections.sort(key=lambda c: c.created_at, reverse=True)
        return collections

    def get_collection(self, collection_name: str) -> CollectionMetadata:
        _, col = self._get_existing_collection(collection_name)
        return self._build_metadata(col)

    def delete_collection(self, collection_name: str) -> None:
        safe_name, _ = self._get_existing_collection(collection_name)
        self._client.delete_collection(name=safe_name)
        logger.info("Deleted Chroma vector collection '%s'", safe_name)

    def delete_document_vectors(
        self, collection_name: str, document_id: str
    ) -> CollectionMetadata | None:
        safe_name, col = self._get_existing_collection(collection_name)
        matching = col.get(where={"document_id": document_id}, include=[])
        matching_ids = matching.get("ids") or []
        if not matching_ids:
            raise DocumentNotInCollectionError(
                f"Document '{document_id}' not found in collection '{safe_name}'."
            )

        col.delete(ids=matching_ids)
        remaining = col.count()
        if remaining == 0:
            self._client.delete_collection(name=safe_name)
            logger.info(
                "Removed last document '%s' and deleted Chroma collection '%s'",
                document_id,
                safe_name,
            )
            return None

        logger.info(
            "Removed document '%s' from Chroma collection '%s' (%d vectors remaining)",
            document_id,
            safe_name,
            remaining,
        )
        return self._build_metadata(col)

    def rename_collection(
        self, collection_name: str, new_name: str
    ) -> CollectionMetadata:
        old_safe, col = self._get_existing_collection(collection_name)
        new_safe = _chroma_collection_name(new_name)
        if new_safe == old_safe:
            return self._build_metadata(col)

        try:
            self._client.get_collection(name=new_safe)
        except (NotFoundError, ValueError):
            pass
        else:
            raise ValueError(f"Collection '{new_safe}' already exists.")

        col.modify(name=new_safe)
        renamed = self._client.get_collection(name=new_safe)
        logger.info("Renamed Chroma vector collection '%s' -> '%s'", old_safe, new_safe)
        return self._build_metadata(renamed)
