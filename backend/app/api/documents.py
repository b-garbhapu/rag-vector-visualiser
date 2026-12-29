"""
Document upload, listing, chunk inspection, and deletion endpoints.
"""

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status

from app.models.document import (
    ChunkSetDetailResponse,
    ChunkSetListResponse,
    CreateChunkSetRequest,
    DeleteDocumentResponse,
    DocumentChunksResponse,
    DocumentListResponse,
    DocumentMetadata,
)
from app.services.document_service import (
    DocumentNotFoundError,
    DocumentService,
    DocumentTooLargeError,
    DocumentValidationError,
)
from app.services.ollama_service import (
    OllamaConnectionError,
    OllamaModelError,
    OllamaService,
)

router = APIRouter(prefix="/api/documents", tags=["documents"])


def get_document_service() -> DocumentService:
    """Dependency provider for DocumentService."""
    return DocumentService()


@router.post(
    "/upload",
    response_model=DocumentChunksResponse,
    status_code=status.HTTP_201_CREATED,
)
async def upload_document(
    file: UploadFile = File(...),
    strategy: str = Form("markdown_recursive"),
    min_tokens: int | None = Form(None),
    max_tokens: int | None = Form(None),
    overlap: int | None = Form(None),
    embedding_model: str | None = Form(None),
    chunk_set_label: str | None = Form(None),
    service: DocumentService = Depends(get_document_service),
) -> DocumentChunksResponse:
    """Upload a document, validate it, chunk it (including semantic), and persist metadata."""
    raw_bytes = await file.read()
    try:
        if strategy == "semantic":
            ollama = OllamaService()
            model_name = (embedding_model or "").strip()
            if not model_name:
                models = await ollama.list_models()
                embed_candidates = [m for m in models if m.supports_embedding] or [
                    m for m in models if not m.capabilities
                ]
                if not embed_candidates:
                    raise HTTPException(
                        status_code=status.HTTP_400_BAD_REQUEST,
                        detail="No Ollama embedding model available for semantic chunking.",
                    )
                model_name = embed_candidates[0].name

            doc, chunks = await service.ingest_semantic(
                filename=file.filename or "",
                raw_bytes=raw_bytes,
                ollama=ollama,
                embedding_model=model_name,
                min_tokens=min_tokens,
                max_tokens=max_tokens,
                overlap=overlap,
                chunk_set_label=chunk_set_label,
            )
        else:
            doc, chunks = service.ingest_markdown(
                filename=file.filename or "",
                raw_bytes=raw_bytes,
                strategy=strategy,
                min_tokens=min_tokens,
                max_tokens=max_tokens,
                overlap=overlap,
                chunk_set_label=chunk_set_label,
            )
    except OllamaConnectionError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)
        ) from exc
    except OllamaModelError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)
        ) from exc
    except DocumentTooLargeError as exc:
        raise HTTPException(status_code=status.HTTP_413_CONTENT_TOO_LARGE, detail=str(exc)) from exc
    except DocumentValidationError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    return DocumentChunksResponse(document=doc, chunks=chunks)


@router.get("", response_model=DocumentListResponse)
async def list_documents(
    service: DocumentService = Depends(get_document_service),
) -> DocumentListResponse:
    """List all ingested Markdown documents."""
    docs = service.list_documents()
    return DocumentListResponse(documents=docs, total=len(docs))


@router.get("/chunk-sets", response_model=ChunkSetListResponse)
async def list_all_chunk_sets(
    service: DocumentService = Depends(get_document_service),
) -> ChunkSetListResponse:
    """List all chunk sets across every uploaded document."""
    sets = service.list_chunk_sets()
    return ChunkSetListResponse(chunk_sets=sets, total=len(sets))


@router.get("/chunk-sets/{chunk_set_id}", response_model=ChunkSetDetailResponse)
async def get_chunk_set_detail(
    chunk_set_id: str,
    service: DocumentService = Depends(get_document_service),
) -> ChunkSetDetailResponse:
    """Inspect a single chunk set and all of its chunks."""
    try:
        cs_meta, chunks = service.get_chunk_set(chunk_set_id)
    except DocumentNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    return ChunkSetDetailResponse(chunk_set=cs_meta, chunks=chunks)


@router.get("/{document_id}/chunk-sets", response_model=ChunkSetListResponse)
async def list_document_chunk_sets(
    document_id: str,
    service: DocumentService = Depends(get_document_service),
) -> ChunkSetListResponse:
    """List all chunk sets belonging to a single document."""
    try:
        sets = service.list_chunk_sets(document_id=document_id)
    except DocumentNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    return ChunkSetListResponse(chunk_sets=sets, total=len(sets))


@router.post(
    "/{document_id}/chunk-sets",
    response_model=ChunkSetDetailResponse,
    status_code=status.HTTP_201_CREATED,
)
async def create_document_chunk_set(
    document_id: str,
    request: CreateChunkSetRequest,
    service: DocumentService = Depends(get_document_service),
) -> ChunkSetDetailResponse:
    """Create an additional chunk set for an existing document without re-uploading."""
    try:
        ollama = None
        model_name = (request.embedding_model or "").strip() or None
        if request.strategy == "semantic":
            ollama = OllamaService()
            if not model_name:
                models = await ollama.list_models()
                embed_candidates = [m for m in models if m.supports_embedding] or [
                    m for m in models if not m.capabilities
                ]
                if not embed_candidates:
                    raise HTTPException(
                        status_code=status.HTTP_400_BAD_REQUEST,
                        detail="No Ollama embedding model available for semantic chunking.",
                    )
                model_name = embed_candidates[0].name

        cs_meta, chunks = await service.create_chunk_set(
            document_id=document_id,
            strategy=request.strategy,
            min_tokens=request.min_tokens,
            max_tokens=request.max_tokens,
            overlap=request.overlap,
            label=request.label,
            ollama=ollama,
            embedding_model=model_name,
        )
    except DocumentNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except OllamaConnectionError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)
        ) from exc
    except OllamaModelError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)
        ) from exc
    except DocumentTooLargeError as exc:
        raise HTTPException(status_code=status.HTTP_413_CONTENT_TOO_LARGE, detail=str(exc)) from exc
    except DocumentValidationError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    return ChunkSetDetailResponse(chunk_set=cs_meta, chunks=chunks)


@router.delete("/{document_id}/chunk-sets/{chunk_set_id}")
async def delete_document_chunk_set(
    document_id: str,
    chunk_set_id: str,
    service: DocumentService = Depends(get_document_service),
) -> dict[str, bool | str]:
    """Delete an extra chunk set for a document."""
    try:
        service.delete_chunk_set(document_id, chunk_set_id)
    except DocumentNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except DocumentValidationError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    return {"deleted": True, "chunk_set_id": chunk_set_id}


@router.get("/{document_id}", response_model=DocumentMetadata)
async def get_document(
    document_id: str,
    service: DocumentService = Depends(get_document_service),
) -> DocumentMetadata:
    """Return metadata for a single ingested document."""
    try:
        doc, _ = service.get_document_and_chunks(document_id)
    except DocumentNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    return doc


@router.get("/{document_id}/chunks", response_model=DocumentChunksResponse)
async def get_document_chunks(
    document_id: str,
    service: DocumentService = Depends(get_document_service),
) -> DocumentChunksResponse:
    """Return metadata and all chunks for a single ingested document."""
    try:
        doc, chunks = service.get_document_and_chunks(document_id)
    except DocumentNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    return DocumentChunksResponse(document=doc, chunks=chunks)


@router.delete("/{document_id}", response_model=DeleteDocumentResponse)
async def delete_document(
    document_id: str,
    service: DocumentService = Depends(get_document_service),
) -> DeleteDocumentResponse:
    """Delete a stored document and its chunk metadata."""
    try:
        service.delete_document(document_id)
    except DocumentNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    return DeleteDocumentResponse(deleted=True, document_id=document_id)
