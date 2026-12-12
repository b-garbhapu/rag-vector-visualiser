"""
Pydantic schemas for semantic search and query projection.
"""

from pydantic import BaseModel, Field

from app.models.vector import ProjectionAlgorithm


class SearchRequest(BaseModel):
    """Request payload for semantic vector search."""

    collection_name: str
    query: str = Field(min_length=1)
    top_k: int = Field(default=10, ge=1, le=50)
    algorithm: ProjectionAlgorithm = "pca"
    dimensions: int = Field(default=2, ge=2, le=3)
    document_ids: list[str] | None = None
    min_similarity: float | None = Field(default=None, ge=-1.0, le=1.0)


class QueryPoint(BaseModel):
    """Query embedding projected into the collection's existing 2D or 3D space."""

    x: float
    y: float
    z: float | None = None


class SearchResultItem(BaseModel):
    """Single ranked retrieval match with high-dimensional similarity score."""

    rank: int
    chunk_id: str
    document_id: str
    filename: str
    chunk_index: int
    heading: str
    start_line: int
    end_line: int
    similarity_score: float
    text_preview: str
    text: str


class SearchResponse(BaseModel):
    """Response payload containing ranked search hits and projected query coordinates."""

    collection_name: str
    embedding_model: str
    algorithm: ProjectionAlgorithm
    dimensions: int
    query: str
    query_point: QueryPoint
    results: list[SearchResultItem]
