"""
RAG answer generation endpoint using local Ollama LLMs and retrieved vector context.
"""

import logging

from fastapi import APIRouter, Depends, HTTPException, status

from app.api.embeddings import get_ollama_service, get_vector_store
from app.models.generation import CitationItem, GenerateRequest, GenerateResponse
from app.services.ollama_service import (
    OllamaConnectionError,
    OllamaModelError,
    OllamaService,
)
from app.services.rag_service import synthesize_grounded_answer
from app.vector_store.base import (
    CollectionNotFoundError,
    IncompatibleEmbeddingSpaceError,
    StoredVectorRecord,
    VectorStore,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/generate", tags=["generation"])


@router.post("", response_model=GenerateResponse)
async def generate_rag_answer(
    request: GenerateRequest,
    vector_store: VectorStore = Depends(get_vector_store),
    ollama: OllamaService = Depends(get_ollama_service),
) -> GenerateResponse:
    """Retrieve (or use specified) chunks and generate a grounded answer via Ollama."""
    query_text = request.query.strip()
    if not query_text:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Query text cannot be empty.",
        )

    try:
        meta = vector_store.get_collection(request.collection_name)
    except CollectionNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)
        ) from exc

    citations: list[CitationItem] = []

    if request.chunk_ids:
        records = vector_store.get_collection_vectors(meta.collection_name)
        by_id: dict[str, StoredVectorRecord] = {r.chunk_id: r for r in records}
        for rank_idx, cid in enumerate(request.chunk_ids, start=1):
            rec = by_id.get(cid)
            if rec is None:
                continue
            preview = rec.text[:180].replace("\n", " ") + (
                "..." if len(rec.text) > 180 else ""
            )
            citations.append(
                CitationItem(
                    citation_index=len(citations) + 1,
                    rank=rank_idx,
                    chunk_id=rec.chunk_id,
                    document_id=rec.document_id,
                    filename=rec.filename,
                    chunk_index=rec.chunk_index,
                    heading=rec.heading,
                    start_line=rec.start_line,
                    end_line=rec.end_line,
                    similarity_score=None,
                    text_preview=preview,
                    text=rec.text,
                )
            )
    else:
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

        try:
            hits = vector_store.query_vectors(
                collection_name=meta.collection_name,
                query_vector=embeddings[0],
                top_k=request.top_k,
            )
        except IncompatibleEmbeddingSpaceError as exc:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT, detail=str(exc)
            ) from exc

        if request.min_similarity is not None:
            hits = [h for h in hits if h.similarity_score >= request.min_similarity]

        for rank_idx, hit in enumerate(hits, start=1):
            rec = hit.record
            preview = rec.text[:180].replace("\n", " ") + (
                "..." if len(rec.text) > 180 else ""
            )
            citations.append(
                CitationItem(
                    citation_index=rank_idx,
                    rank=rank_idx,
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

    if not citations:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No matching context chunks available to generate an answer.",
        )

    try:
        answer, context_used, cited_indices = await synthesize_grounded_answer(
            query=query_text,
            citations=citations,
            llm_model=request.llm_model,
            ollama=ollama,
        )
    except OllamaConnectionError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)
        ) from exc
    except OllamaModelError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)
        ) from exc

    logger.info(
        "Generated RAG answer for '%s' using '%s' with %d context chunks (%d cited)",
        meta.collection_name,
        request.llm_model,
        len(citations),
        len(cited_indices),
    )

    return GenerateResponse(
        collection_name=meta.collection_name,
        embedding_model=meta.embedding_model,
        llm_model=request.llm_model,
        query=query_text,
        answer=answer,
        context_used=context_used,
        citations=citations,
        cited_indices=cited_indices,
    )
