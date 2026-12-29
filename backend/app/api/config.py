"""
Application configuration inspection and runtime update endpoints.
"""

from pathlib import Path
from typing import Literal
from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel, Field

from app.config import settings

router = APIRouter(prefix="/api/config", tags=["config"])


class AppConfigResponse(BaseModel):
    """Current runtime configuration and storage locations."""

    app_name: str
    app_version: str
    ollama_base_url: str
    vector_backend: str
    vector_store_backend: Literal["numpy", "chroma", "qdrant"]
    chroma_hnsw_search_ef: int
    chroma_hnsw_construction_ef: int
    chroma_hnsw_m: int
    max_file_size_mb: int
    max_document_chars: int
    max_chunks_per_document: int
    min_chunk_tokens: int
    max_chunk_tokens: int
    chunk_overlap: int
    allowed_extensions: list[str]
    storage_paths: dict[str, str]


class AppConfigUpdateRequest(BaseModel):
    """Mutable runtime settings that can be adjusted from the Settings UI."""

    ollama_base_url: str | None = None
    vector_store_backend: Literal["numpy", "chroma", "qdrant"] | None = None
    chroma_hnsw_search_ef: int | None = Field(default=None, ge=10, le=2000)
    chroma_hnsw_construction_ef: int | None = Field(default=None, ge=10, le=2000)
    chroma_hnsw_m: int | None = Field(default=None, ge=4, le=128)
    max_file_size_mb: int | None = Field(default=None, ge=1, le=50)
    max_document_chars: int | None = Field(default=None, ge=1000, le=1_000_000)
    max_chunks_per_document: int | None = Field(default=None, ge=10, le=5000)
    min_chunk_tokens: int | None = Field(default=None, ge=20, le=2000)
    max_chunk_tokens: int | None = Field(default=None, ge=50, le=4000)
    chunk_overlap: int | None = Field(default=None, ge=0, le=1000)


def _vector_backend_label() -> str:
    b = settings.VECTOR_STORE_BACKEND.strip().lower()
    if b == "chroma":
        return "ChromaVectorStore"
    if b == "qdrant":
        return "QdrantVectorStore"
    return "LocalNumpyVectorStore"


def _snapshot() -> AppConfigResponse:
    raw_backend = settings.VECTOR_STORE_BACKEND.strip().lower()
    active_backend: Literal["numpy", "chroma", "qdrant"] = (
        raw_backend if raw_backend in ("chroma", "qdrant") else "numpy"
    )
    return AppConfigResponse(
        app_name=settings.APP_NAME,
        app_version=settings.APP_VERSION,
        ollama_base_url=settings.OLLAMA_BASE_URL,
        vector_backend=_vector_backend_label(),
        vector_store_backend=active_backend,
        chroma_hnsw_search_ef=settings.CHROMA_HNSW_SEARCH_EF,
        chroma_hnsw_construction_ef=settings.CHROMA_HNSW_CONSTRUCTION_EF,
        chroma_hnsw_m=settings.CHROMA_HNSW_M,
        max_file_size_mb=settings.MAX_FILE_SIZE_MB,
        max_document_chars=settings.MAX_DOCUMENT_CHARS,
        max_chunks_per_document=settings.MAX_CHUNKS_PER_DOCUMENT,
        min_chunk_tokens=settings.MIN_CHUNK_TOKENS,
        max_chunk_tokens=settings.MAX_CHUNK_TOKENS,
        chunk_overlap=settings.CHUNK_OVERLAP,
        allowed_extensions=list(settings.ALLOWED_EXTENSIONS),
        storage_paths={
            "documents": str(Path(settings.documents_dir).resolve()),
            "metadata": str(Path(settings.metadata_dir).resolve()),
            "vectors": str(Path(settings.vectors_dir).resolve()),
            "chroma": str(Path(settings.chroma_dir).resolve()),
            "qdrant": str(Path(settings.qdrant_dir).resolve()),
            "experiments": str(Path(settings.experiments_dir).resolve()),
        },
    )


@router.get("", response_model=AppConfigResponse)
async def get_config() -> AppConfigResponse:
    """Return active backend configuration, ingestion limits, and storage directories."""
    return _snapshot()


@router.patch("", response_model=AppConfigResponse)
async def update_config(request: AppConfigUpdateRequest) -> AppConfigResponse:
    """Update mutable runtime configuration limits and Ollama URL."""
    next_min = (
        request.min_chunk_tokens
        if request.min_chunk_tokens is not None
        else settings.MIN_CHUNK_TOKENS
    )
    next_max = (
        request.max_chunk_tokens
        if request.max_chunk_tokens is not None
        else settings.MAX_CHUNK_TOKENS
    )
    next_overlap = (
        request.chunk_overlap
        if request.chunk_overlap is not None
        else settings.CHUNK_OVERLAP
    )

    if next_min >= next_max:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="min_chunk_tokens must be smaller than max_chunk_tokens.",
        )
    if next_overlap >= next_max:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="chunk_overlap must be smaller than max_chunk_tokens.",
        )

    if request.ollama_base_url is not None:
        cleaned_url = request.ollama_base_url.strip().rstrip("/")
        if not (cleaned_url.startswith("http://") or cleaned_url.startswith("https://")):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="ollama_base_url must start with http:// or https://.",
            )
        settings.OLLAMA_BASE_URL = cleaned_url

    if request.vector_store_backend is not None:
        settings.VECTOR_STORE_BACKEND = request.vector_store_backend
    if request.chroma_hnsw_search_ef is not None:
        settings.CHROMA_HNSW_SEARCH_EF = request.chroma_hnsw_search_ef
    if request.chroma_hnsw_construction_ef is not None:
        settings.CHROMA_HNSW_CONSTRUCTION_EF = request.chroma_hnsw_construction_ef
    if request.chroma_hnsw_m is not None:
        settings.CHROMA_HNSW_M = request.chroma_hnsw_m
    if request.max_file_size_mb is not None:
        settings.MAX_FILE_SIZE_MB = request.max_file_size_mb
    if request.max_document_chars is not None:
        settings.MAX_DOCUMENT_CHARS = request.max_document_chars
    if request.max_chunks_per_document is not None:
        settings.MAX_CHUNKS_PER_DOCUMENT = request.max_chunks_per_document
    settings.MIN_CHUNK_TOKENS = next_min
    settings.MAX_CHUNK_TOKENS = next_max
    settings.CHUNK_OVERLAP = next_overlap

    return _snapshot()
