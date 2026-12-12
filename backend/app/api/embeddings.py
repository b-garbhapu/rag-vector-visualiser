"""
Embedding model discovery, vector generation, and collection management endpoints.
"""

from fastapi import APIRouter, Depends, HTTPException, status

from app.api.documents import get_document_service
from app.config import settings
from app.models.document import ChunkItem
from app.models.embedding import (
    CollectionListResponse,
    DeleteCollectionDocumentResponse,
    EmbeddingModelsResponse,
    GenerateEmbeddingsRequest,
    GenerateEmbeddingsResponse,
)
from app.services.document_service import DocumentNotFoundError, DocumentService
from app.services.ollama_service import (
    OllamaConnectionError,
    OllamaModelError,
    OllamaService,
)
from app.vector_store.base import (
    CollectionNotFoundError,
    DocumentNotInCollectionError,
    IncompatibleEmbeddingSpaceError,
    StoredVectorRecord,
    VectorStore,
)
from app.vector_store.local_store import LocalNumpyVectorStore, sanitize_collection_name
from app.visualisation.projector import VectorProjector

router = APIRouter(prefix="/api/embeddings", tags=["embeddings"])

EMBED_BATCH_SIZE = 32


def get_ollama_service() -> OllamaService:
    """Dependency provider for OllamaService."""
    return OllamaService()


def get_vector_store() -> VectorStore:
    """Dependency provider for the active VectorStore implementation."""
    return LocalNumpyVectorStore()


@router.get("/models", response_model=EmbeddingModelsResponse)
async def list_embedding_models(
    ollama: OllamaService = Depends(get_ollama_service),
) -> EmbeddingModelsResponse:
    """Discover locally available Ollama models dynamically."""
    try:
        models = await ollama.list_models()
    except OllamaConnectionError as exc:
        return EmbeddingModelsResponse(
            connected=False,
            base_url=settings.OLLAMA_BASE_URL,
            models=[],
            error=str(exc),
        )

    return EmbeddingModelsResponse(
        connected=True,
        base_url=settings.OLLAMA_BASE_URL,
        models=models,
    )


@router.get("/collections", response_model=CollectionListResponse)
async def list_collections(
    vector_store: VectorStore = Depends(get_vector_store),
) -> CollectionListResponse:
    """List all persisted vector collections."""
    collections = vector_store.list_collections()
    return CollectionListResponse(collections=collections, total=len(collections))


@router.delete("/collections/{collection_name}")
async def delete_collection(
    collection_name: str,
    vector_store: VectorStore = Depends(get_vector_store),
) -> dict[str, str | bool]:
    """Delete a vector collection."""
    try:
        vector_store.delete_collection(collection_name)
    except CollectionNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    VectorProjector().invalidate_collection(sanitize_collection_name(collection_name))
    return {"deleted": True, "collection_name": collection_name}


@router.delete(
    "/collections/{collection_name}/documents/{document_id}",
    response_model=DeleteCollectionDocumentResponse,
)
async def delete_document_from_collection(
    collection_name: str,
    document_id: str,
    vector_store: VectorStore = Depends(get_vector_store),
) -> DeleteCollectionDocumentResponse:
    """Remove only one document's vectors from a collection (or delete collection if empty)."""
    try:
        updated = vector_store.delete_document_vectors(collection_name, document_id)
    except (CollectionNotFoundError, DocumentNotInCollectionError) as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc

    VectorProjector().invalidate_collection(sanitize_collection_name(collection_name))
    return DeleteCollectionDocumentResponse(
        deleted=True,
        collection_name=collection_name,
        document_id=document_id,
        collection_deleted=updated is None,
        collection=updated,
    )


@router.post("/generate", response_model=GenerateEmbeddingsResponse)
async def generate_embeddings(
    request: GenerateEmbeddingsRequest,
    ollama: OllamaService = Depends(get_ollama_service),
    doc_service: DocumentService = Depends(get_document_service),
    vector_store: VectorStore = Depends(get_vector_store),
) -> GenerateEmbeddingsResponse:
    """Generate embeddings for ingested document chunks and store them in a collection."""
    target_doc_ids = request.document_ids
    if not target_doc_ids:
        target_doc_ids = [doc.document_id for doc in doc_service.list_documents()]

    if not target_doc_ids:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No documents available to embed. Upload a Markdown file first.",
        )

    all_chunks: list[ChunkItem] = []
    for doc_id in target_doc_ids:
        try:
            _, chunks = doc_service.get_document_and_chunks(doc_id)
        except DocumentNotFoundError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
        all_chunks.extend(chunks)

    if not all_chunks:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Selected documents contain no chunks to embed.",
        )

    vectors: list[list[float]] = []
    try:
        for start in range(0, len(all_chunks), EMBED_BATCH_SIZE):
            batch_texts = [c.text for c in all_chunks[start : start + EMBED_BATCH_SIZE]]
            vectors.extend(await ollama.embed_texts(request.model, batch_texts))
    except OllamaConnectionError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)
        ) from exc
    except OllamaModelError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    if request.collection_name and request.collection_name.strip():
        collection_name = request.collection_name.strip()
    else:
        base_name = f"col_{sanitize_collection_name(request.model)}"
        if request.create_new_collection:
            existing_names = {c.collection_name for c in vector_store.list_collections()}
            collection_name = base_name
            suffix = 2
            while collection_name in existing_names:
                collection_name = f"{base_name}_{suffix}"
                suffix += 1
        else:
            collection_name = base_name
    records = [
        StoredVectorRecord(
            chunk_id=chunk.chunk_id,
            document_id=chunk.document_id,
            filename=chunk.filename,
            chunk_index=chunk.chunk_index,
            heading=chunk.heading,
            start_line=chunk.start_line,
            end_line=chunk.end_line,
            embedding_model=request.model,
            chunking_strategy=chunk.chunking_strategy,
            text=chunk.text,
            vector=vec,
        )
        for chunk, vec in zip(all_chunks, vectors)
    ]

    try:
        collection = vector_store.upsert_vectors(
            collection_name=collection_name,
            embedding_model=request.model,
            records=records,
        )
    except IncompatibleEmbeddingSpaceError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    return GenerateEmbeddingsResponse(
        collection=collection,
        embedded_chunks=len(records),
    )
