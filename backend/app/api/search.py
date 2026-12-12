"""
Semantic search endpoint: embeds query via Ollama, searches high-dimensional vectors,
and projects the query into the collection's existing 2D/3D coordinate space.
"""

import logging

from fastapi import APIRouter, Depends, HTTPException, status

from app.api.embeddings import get_ollama_service, get_vector_store
from app.api.vectors import get_vector_projector
from app.models.search import (
    QueryPoint,
    SearchRequest,
    SearchResponse,
    SearchResultItem,
)
from app.services.ollama_service import (
    OllamaConnectionError,
    OllamaModelError,
    OllamaService,
)
from app.vector_store.base import (
    CollectionNotFoundError,
    IncompatibleEmbeddingSpaceError,
    VectorStore,
)
from app.visualisation.projector import VectorProjector

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/search", tags=["search"])


@router.post("", response_model=SearchResponse)
async def semantic_search(
    request: SearchRequest,
    vector_store: VectorStore = Depends(get_vector_store),
    ollama: OllamaService = Depends(get_ollama_service),
    projector: VectorProjector = Depends(get_vector_projector),
) -> SearchResponse:
    """Embed a query, rank nearest neighbours in high-D space, and project the query."""
    query_text = request.query.strip()
    if not query_text:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Query text cannot be empty.",
        )

    try:
        meta = vector_store.get_collection(request.collection_name)
        records = vector_store.get_collection_vectors(request.collection_name)
    except CollectionNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)
        ) from exc

    try:
        embeddings = await ollama.embed_texts(meta.embedding_model, [query_text])
    except OllamaConnectionError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)
        ) from exc
    except OllamaModelError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)
        ) from exc

    query_vector = embeddings[0]

    try:
        hits = vector_store.query_vectors(
            collection_name=meta.collection_name,
            query_vector=query_vector,
            top_k=request.top_k,
            document_ids=request.document_ids,
        )
    except IncompatibleEmbeddingSpaceError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT, detail=str(exc)
        ) from exc

    if request.min_similarity is not None:
        hits = [h for h in hits if h.similarity_score >= request.min_similarity]

    qx, qy, qz = projector.transform_query(
        collection_name=meta.collection_name,
        query_vector=query_vector,
        records=records,
        algorithm=request.algorithm,
        dimensions=request.dimensions,
    )

    results: list[SearchResultItem] = []
    for idx, hit in enumerate(hits, start=1):
        rec = hit.record
        preview = rec.text[:180].replace("\n", " ") + (
            "..." if len(rec.text) > 180 else ""
        )
        results.append(
            SearchResultItem(
                rank=idx,
                chunk_id=rec.chunk_id,
                document_id=rec.document_id,
                filename=rec.filename,
                chunk_index=rec.chunk_index,
                heading=rec.heading,
                start_line=rec.start_line,
                end_line=rec.end_line,
                similarity_score=hit.similarity_score,
                text_preview=preview,
                text=rec.text,
            )
        )

    logger.info(
        "Semantic search on '%s' (%s, %dD) returned %d hits",
        meta.collection_name,
        request.algorithm.upper(),
        request.dimensions,
        len(results),
    )

    return SearchResponse(
        collection_name=meta.collection_name,
        embedding_model=meta.embedding_model,
        algorithm=request.algorithm,
        dimensions=request.dimensions,
        query=query_text,
        query_point=QueryPoint(x=qx, y=qy, z=qz),
        results=results,
    )
