"""
Pydantic schemas for Ollama model discovery, embedding generation, and collections.
"""

from pydantic import BaseModel


class OllamaModelInfo(BaseModel):
    """Metadata for a locally available Ollama model."""

    name: str
    size_bytes: int | None = None
    digest: str | None = None
    family: str | None = None
    parameter_size: str | None = None


class EmbeddingModelsResponse(BaseModel):
    """Response schema listing locally discovered Ollama models."""

    connected: bool
    base_url: str
    models: list[OllamaModelInfo]
    error: str | None = None


class GenerateEmbeddingsRequest(BaseModel):
    """Request schema to embed one or more ingested documents into a collection."""

    model: str
    document_ids: list[str] | None = None
    collection_name: str | None = None
    create_new_collection: bool = False


class CollectionMetadata(BaseModel):
    """Metadata recorded for a vector collection (prevents mixing embedding spaces)."""

    collection_name: str
    embedding_model: str
    dimensions: int
    vector_count: int
    document_ids: list[str]
    created_at: str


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
