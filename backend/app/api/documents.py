"""
Document upload, listing, chunk inspection, and deletion endpoints.
"""

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status

from app.models.document import (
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
    service: DocumentService = Depends(get_document_service),
) -> DocumentChunksResponse:
    """Upload a Markdown file, validate it, chunk it, and persist metadata."""
    raw_bytes = await file.read()
    try:
        doc, chunks = service.ingest_markdown(
            filename=file.filename or "",
            raw_bytes=raw_bytes,
            strategy=strategy,
            min_tokens=min_tokens,
            max_tokens=max_tokens,
            overlap=overlap,
        )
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
