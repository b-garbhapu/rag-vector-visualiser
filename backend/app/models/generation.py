"""
Pydantic schemas for RAG answer generation and grounded source citations.
"""

from pydantic import BaseModel, Field


class GenerateRequest(BaseModel):
    """Request payload for grounded RAG answer generation."""

    collection_name: str
    query: str = Field(min_length=1)
    llm_model: str = Field(min_length=1)
    top_k: int = Field(default=5, ge=1, le=20)
    chunk_ids: list[str] | None = None
    min_similarity: float | None = Field(default=None, ge=-1.0, le=1.0)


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
