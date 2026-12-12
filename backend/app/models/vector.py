"""
Pydantic schemas for vector dimensionality reduction and point inspection.
"""

from typing import Literal
from pydantic import BaseModel, Field


ProjectionAlgorithm = Literal["pca", "umap"]


class ProjectionRequest(BaseModel):
    """Request schema to compute or load a 2D/3D projection for a collection."""

    collection_name: str
    algorithm: ProjectionAlgorithm = "pca"
    dimensions: int = Field(default=2, ge=2, le=3)
    force_recompute: bool = False


class ProjectedPoint(BaseModel):
    """A single document chunk projected into 2D or 3D coordinates."""

    chunk_id: str
    document_id: str
    filename: str
    chunk_index: int
    heading: str
    start_line: int
    end_line: int
    embedding_model: str
    chunking_strategy: str
    text_preview: str
    x: float
    y: float
    z: float | None = None
    cluster_id: int = 0


class ProjectionResponse(BaseModel):
    """Response schema containing projected points for visualisation."""

    collection_name: str
    embedding_model: str
    original_dimensions: int
    algorithm: ProjectionAlgorithm
    dimensions: int
    point_count: int
    points: list[ProjectedPoint]


class NeighborChunkItem(BaseModel):
    """A nearest-neighbour chunk computed in original high-dimensional space."""

    chunk_id: str
    document_id: str
    filename: str
    chunk_index: int
    heading: str
    start_line: int
    end_line: int
    similarity_score: float
    text_preview: str


class VectorChunkDetailResponse(BaseModel):
    """Full chunk inspection details for a selected point in the graph."""

    chunk_id: str
    document_id: str
    filename: str
    chunk_index: int
    heading: str
    start_line: int
    end_line: int
    embedding_model: str
    original_dimensions: int
    chunking_strategy: str
    text: str
    neighbors: list[NeighborChunkItem] = Field(default_factory=list)
