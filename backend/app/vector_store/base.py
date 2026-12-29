"""
Abstract VectorStore interface so vector database backends remain interchangeable.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass

from app.models.embedding import CollectionMetadata


class IncompatibleEmbeddingSpaceError(ValueError):
    """Raised when attempting to mix vectors from different models or dimensions."""


class CollectionNotFoundError(FileNotFoundError):
    """Raised when a requested vector collection does not exist."""


class DocumentNotInCollectionError(FileNotFoundError):
    """Raised when a document_id has no vectors in the requested collection."""


@dataclass
class StoredVectorRecord:
    """Represents a single chunk vector and its preserved document metadata."""

    chunk_id: str
    document_id: str
    filename: str
    chunk_index: int
    heading: str
    start_line: int
    end_line: int
    embedding_model: str
    chunking_strategy: str
    text: str
    vector: list[float]


@dataclass
class VectorSearchHit:
    """Represents a nearest-neighbour search result using high-dimensional similarity."""

    record: StoredVectorRecord
    similarity_score: float


class VectorStore(ABC):
    """Common interface for all vector database implementations."""

    @abstractmethod
    def upsert_vectors(
        self,
        collection_name: str,
        embedding_model: str,
        records: list[StoredVectorRecord],
    ) -> CollectionMetadata:
        """Insert or update vectors in a collection, enforcing model & dimension compatibility."""

    @abstractmethod
    def get_collection_vectors(self, collection_name: str) -> list[StoredVectorRecord]:
        """Return all stored vector records for a collection."""

    @abstractmethod
    def query_vectors(
        self,
        collection_name: str,
        query_vector: list[float],
        top_k: int = 10,
        document_ids: list[str] | None = None,
    ) -> list[VectorSearchHit]:
        """Find nearest neighbours using original high-dimensional cosine similarity."""

    @abstractmethod
    def list_collections(self) -> list[CollectionMetadata]:
        """List all persisted vector collections."""

    @abstractmethod
    def get_collection(self, collection_name: str) -> CollectionMetadata:
        """Return metadata for a single collection."""

    @abstractmethod
    def delete_collection(self, collection_name: str) -> None:
        """Delete an entire vector collection."""

    @abstractmethod
    def delete_document_vectors(
        self, collection_name: str, document_id: str
    ) -> CollectionMetadata | None:
        """Remove all vectors belonging to document_id; delete collection if empty."""

    @abstractmethod
    def rename_collection(
        self, collection_name: str, new_name: str
    ) -> CollectionMetadata:
        """Rename an existing collection while preserving all vectors and metadata."""
