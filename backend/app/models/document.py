"""
Pydantic schemas for documents and chunks.
"""

from pydantic import BaseModel


class ChunkItem(BaseModel):
    """Represents a single chunk with document and source-line metadata."""

    chunk_id: str
    document_id: str
    filename: str
    chunk_index: int
    heading: str
    start_line: int
    end_line: int
    token_count: int
    chunking_strategy: str
    text: str


class DocumentMetadata(BaseModel):
    """Metadata recorded for an ingested Markdown document."""

    document_id: str
    filename: str
    file_size_bytes: int
    char_count: int
    chunk_count: int
    chunking_strategy: str
    min_tokens: int
    max_tokens: int
    overlap: int
    created_at: str


class DocumentListResponse(BaseModel):
    """Response schema for listing ingested documents."""

    documents: list[DocumentMetadata]
    total: int


class DocumentChunksResponse(BaseModel):
    """Response schema for inspecting a document's chunks."""

    document: DocumentMetadata
    chunks: list[ChunkItem]


class DeleteDocumentResponse(BaseModel):
    """Response schema after deleting a document."""

    deleted: bool
    document_id: str
