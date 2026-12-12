"""
Pydantic schemas for RAG experiment tracking and side-by-side comparison.
"""

from typing import Literal
from pydantic import BaseModel, Field

from app.models.generation import GenerateResponse
from app.models.search import SearchResultItem
from app.models.vector import ProjectionAlgorithm


ChunkingStrategyName = Literal["markdown_recursive", "markdown_aware", "fixed_size"]


class ExperimentCreateRequest(BaseModel):
    """Request schema to create and index a new RAG experiment."""

    name: str = Field(min_length=1, max_length=120)
    description: str = ""
    document_ids: list[str] | None = None
    chunking_strategy: ChunkingStrategyName = "markdown_recursive"
    min_tokens: int = Field(default=100, ge=20, le=2000)
    max_tokens: int = Field(default=800, ge=50, le=4000)
    overlap: int = Field(default=120, ge=0, le=1000)
    embedding_model: str = Field(min_length=1)
    projection_algorithm: ProjectionAlgorithm = "pca"
    top_k: int = Field(default=5, ge=1, le=25)


class ExperimentRecord(BaseModel):
    """Persisted metadata for a reproducible RAG experiment."""

    experiment_id: str
    name: str
    description: str
    created_at: str
    document_ids: list[str]
    filenames: list[str]
    chunking_strategy: str
    min_tokens: int
    max_tokens: int
    overlap: int
    chunk_count: int
    embedding_model: str
    embedding_dimensions: int
    collection_name: str
    projection_algorithm: ProjectionAlgorithm
    top_k: int


class ExperimentListResponse(BaseModel):
    """Response schema listing persisted experiments."""

    experiments: list[ExperimentRecord]
    total: int


class DeleteExperimentResponse(BaseModel):
    """Response schema for experiment deletion."""

    deleted: bool
    experiment_id: str


class ExperimentCompareRequest(BaseModel):
    """Request schema to compare 2–4 experiments against the same query."""

    experiment_ids: list[str] = Field(min_length=2, max_length=4)
    query: str = Field(min_length=1)
    top_k: int | None = Field(default=None, ge=1, le=25)
    llm_model: str | None = None


class ExperimentComparisonEntry(BaseModel):
    """Retrieval results and summary metrics for a single experiment in a comparison."""

    experiment: ExperimentRecord
    results: list[SearchResultItem]
    top_score: float | None = None
    avg_score: float | None = None
    generated_answer: GenerateResponse | None = None


class ExperimentCompareResponse(BaseModel):
    """Side-by-side retrieval comparison across experiments."""

    query: str
    entries: list[ExperimentComparisonEntry]
