"""
Pydantic schemas for Ollama model discovery, embedding generation, and collections.
"""

from typing import Literal
from pydantic import BaseModel, Field


class OllamaModelInfo(BaseModel):
    """Metadata for a locally available Ollama model."""

    name: str
    size_bytes: int | None = None
    digest: str | None = None
    family: str | None = None
    parameter_size: str | None = None
    capabilities: list[str] = Field(default_factory=list)
    supports_embedding: bool = False
    supports_completion: bool = False


class EmbeddingModelsResponse(BaseModel):
    """Response schema listing locally discovered Ollama models."""

    connected: bool
    base_url: str
    models: list[OllamaModelInfo]
    error: str | None = None


class GenerateEmbeddingsRequest(BaseModel):
    """Request schema to embed one or more chunk sets (or documents) into a collection."""

    model: str
    document_ids: list[str] | None = None
    chunk_set_ids: list[str] | None = None
    collection_name: str | None = None
    create_new_collection: bool = False
    vector_backend: Literal["numpy", "chroma", "qdrant"] | None = None


class CollectionMetadata(BaseModel):
    """Metadata recorded for a vector collection (prevents mixing embedding spaces)."""

    collection_name: str
    embedding_model: str
    dimensions: int
    vector_count: int
    document_ids: list[str]
    created_at: str
    vector_backend: str = "numpy"


class GenerateEmbeddingsResponse(BaseModel):
    """Response schema after generating and storing chunk embeddings."""

    collection: CollectionMetadata
    embedded_chunks: int


class CollectionListResponse(BaseModel):
    """Response schema listing available vector collections."""

    collections: list[CollectionMetadata]
    total: int


class DeleteCollectionDocumentResponse(BaseModel):
    """Response schema after removing a single document's vectors from a collection."""

    deleted: bool
    collection_name: str
    document_id: str
    collection_deleted: bool
    collection: CollectionMetadata | None = None


class RenameCollectionRequest(BaseModel):
    """Request schema to rename an existing vector collection."""

    new_name: str


class RenameCollectionResponse(BaseModel):
    """Response schema after renaming a vector collection."""

    old_name: str
    collection: CollectionMetadata
