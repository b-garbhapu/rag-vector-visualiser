"""
Pydantic schemas for RAG answer generation and grounded source citations.
"""

from typing import Literal

from pydantic import BaseModel, Field


class GenerateHistoryHitRef(BaseModel):
    """Optional retrieval hit reference passed when logging a RAG answer to history."""

    chunk_id: str
    rank: int
    similarity_score: float


class GenerateQueryPoint(BaseModel):
    """Optional projected query coordinate passed when logging a RAG answer to history."""

    x: float
    y: float
    z: float | None = None


class GenerateRequest(BaseModel):
    """Request payload for grounded RAG answer generation."""

    collection_name: str
    query: str = Field(min_length=1)
    llm_model: str = Field(min_length=1)
    top_k: int = Field(default=5, ge=1, le=20)
    chunk_ids: list[str] | None = None
    min_similarity: float | None = Field(default=None, ge=-1.0, le=1.0)
    record_history: bool = False
    history_entry_id: str | None = None
    search_mode: Literal["vector", "bm25", "hybrid"] = "vector"
    hybrid_alpha: float = Field(default=0.7, ge=0.0, le=1.0)
    algorithm: Literal["pca", "umap"] = "pca"
    dimensions: int = Field(default=2, ge=2, le=3)
    query_point: GenerateQueryPoint | None = None
    hits: list[GenerateHistoryHitRef] | None = None


class CitationItem(BaseModel):
    """A retrieved chunk used as context and exposed as a verifiable citation."""

    citation_index: int
    rank: int
    chunk_id: str
    document_id: str
    filename: str
    chunk_index: int
    heading: str
    start_line: int
    end_line: int
    similarity_score: float | None = None
    text_preview: str
    text: str


class GenerateResponse(BaseModel):
    """Response payload containing generated answer, exact context, and grounded citations."""

    collection_name: str
    embedding_model: str
    llm_model: str
    query: str
    answer: str
    context_used: str
    citations: list[CitationItem]
    cited_indices: list[int]
