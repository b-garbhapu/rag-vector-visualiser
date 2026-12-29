"""
Pydantic schemas for semantic search and query projection.
"""

from typing import Literal
from pydantic import BaseModel, Field

from app.models.generation import GenerateResponse
from app.models.vector import ProjectionAlgorithm

SearchMode = Literal["vector", "bm25", "hybrid"]


class SearchRequest(BaseModel):
    """Request payload for semantic vector search."""

    collection_name: str
    query: str = Field(min_length=1)
    top_k: int = Field(default=10, ge=1, le=50)
    algorithm: ProjectionAlgorithm = "pca"
    dimensions: int = Field(default=2, ge=2, le=3)
    document_ids: list[str] | None = None
    min_similarity: float | None = Field(default=None, ge=-1.0, le=1.0)
    search_mode: SearchMode = "vector"
    hybrid_alpha: float = Field(default=0.7, ge=0.0, le=1.0)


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
    search_mode: SearchMode = "vector"
    hybrid_alpha: float = 0.7
    query: str
    query_point: QueryPoint
    results: list[SearchResultItem]
    history_entry_id: str | None = None


class SearchHistoryHitRef(BaseModel):
    """Lightweight reference to a ranked chunk hit (no duplicated chunk text)."""

    chunk_id: str
    rank: int
    similarity_score: float


class SearchHistoryCitationRef(BaseModel):
    """Lightweight citation reference stored alongside a generated RAG answer."""

    citation_index: int
    rank: int
    chunk_id: str
    similarity_score: float | None = None


class SearchHistoryGenerationMetrics(BaseModel):
    """Timing and token metrics captured during RAG answer generation."""

    ttft_ms: int | None = None
    total_duration_ms: int | None = None
    eval_duration_ms: int | None = None
    prompt_eval_count: int | None = None
    eval_count: int | None = None
    tokens_per_second: float | None = None


class SearchHistoryAnswerSnapshot(BaseModel):
    """Generated RAG answer, citation refs, and metrics persisted in search history."""

    llm_model: str
    answer: str
    citations: list[SearchHistoryCitationRef] = Field(default_factory=list)
    cited_indices: list[int] = Field(default_factory=list)
    metrics: SearchHistoryGenerationMetrics | None = None


class SearchHistoryEntry(BaseModel):
    """Persisted record of a past semantic/BM25/hybrid search query."""

    entry_id: str
    created_at: str
    query: str
    collection_name: str
    embedding_model: str
    search_mode: SearchMode = "vector"
    hybrid_alpha: float = 0.7
    top_k: int
    min_similarity: float | None = None
    algorithm: ProjectionAlgorithm = "pca"
    dimensions: int = 2
    query_point: QueryPoint | None = None
    result_count: int
    top_score: float | None = None
    avg_score: float | None = None
    chunk_ids: list[str] = Field(default_factory=list)
    hits: list[SearchHistoryHitRef] = Field(default_factory=list)
    generated_answer: SearchHistoryAnswerSnapshot | None = None


class SearchHistoryResponse(BaseModel):
    """Response payload listing recent search history entries."""

    entries: list[SearchHistoryEntry]
    total: int


class HistoryReplayResponse(BaseModel):
    """Hydrated search snapshot, optional RAG answer, and saved metrics."""

    search: SearchResponse
    generated_answer: GenerateResponse | None = None
    stats: SearchHistoryGenerationMetrics | None = None
