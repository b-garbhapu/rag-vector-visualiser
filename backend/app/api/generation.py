"""
RAG answer generation endpoint using local Ollama LLMs and retrieved vector context.
"""

from collections.abc import AsyncIterator
from datetime import datetime, timezone
import json
import logging
import time
from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import StreamingResponse

from app.api.embeddings import (
    get_ollama_service,
    get_vector_store,
    resolve_collection_store,
)
from app.api.search import _attach_answer_to_history, _record_history
from app.models.generation import CitationItem, GenerateRequest, GenerateResponse
from app.models.search import (
    QueryPoint,
    SearchHistoryAnswerSnapshot,
    SearchHistoryCitationRef,
    SearchHistoryEntry,
    SearchHistoryGenerationMetrics,
    SearchHistoryHitRef,
)
from app.services.ollama_service import (
    OllamaConnectionError,
    OllamaModelError,
    OllamaService,
)
from app.services.rag_service import (
    SYSTEM_PROMPT,
    build_rag_context,
    extract_valid_cited_indices,
    synthesize_grounded_answer,
)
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

    target_store = resolve_collection_store(request.collection_name, vector_store)
    try:
        meta = target_store.get_collection(request.collection_name)
    except CollectionNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)
        ) from exc

    citations: list[CitationItem] = []

    if request.chunk_ids:
        records = target_store.get_collection_vectors(meta.collection_name)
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
            hits = target_store.query_vectors(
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

    if request.record_history:
        score_by_id: dict[str, float] = {}
        hit_refs: list[SearchHistoryHitRef] = []
        if request.hits:
            hit_refs = [
                SearchHistoryHitRef(
                    chunk_id=h.chunk_id,
                    rank=h.rank,
                    similarity_score=h.similarity_score,
                )
                for h in request.hits
            ]
            score_by_id = {h.chunk_id: h.similarity_score for h in request.hits}
        else:
            hit_refs = [
                SearchHistoryHitRef(
                    chunk_id=c.chunk_id,
                    rank=c.rank,
                    similarity_score=c.similarity_score or 0.0,
                )
                for c in citations
            ]
            score_by_id = {
                c.chunk_id: c.similarity_score
                for c in citations
                if c.similarity_score is not None
            }

        scores = [h.similarity_score for h in hit_refs]
        qp = (
            QueryPoint(
                x=request.query_point.x,
                y=request.query_point.y,
                z=request.query_point.z,
            )
            if request.query_point is not None
            else None
        )
        answer_snapshot = SearchHistoryAnswerSnapshot(
            llm_model=request.llm_model,
            answer=answer,
            citations=[
                SearchHistoryCitationRef(
                    citation_index=c.citation_index,
                    rank=c.rank,
                    chunk_id=c.chunk_id,
                    similarity_score=score_by_id.get(
                        c.chunk_id, c.similarity_score
                    ),
                )
                for c in citations
            ],
            cited_indices=cited_indices,
        )

        attached = (
            _attach_answer_to_history(request.history_entry_id, answer_snapshot)
            if request.history_entry_id
            else False
        )
        if not attached:
            _record_history(
                SearchHistoryEntry(
                    entry_id=f"hist-{uuid4().hex[:10]}",
                    created_at=datetime.now(timezone.utc).isoformat(),
                    query=query_text,
                    collection_name=meta.collection_name,
                    embedding_model=meta.embedding_model,
                    search_mode=request.search_mode,
                    hybrid_alpha=request.hybrid_alpha,
                    top_k=request.top_k,
                    min_similarity=request.min_similarity,
                    algorithm=request.algorithm,
                    dimensions=request.dimensions,
                    query_point=qp,
                    result_count=len(hit_refs),
                    top_score=max(scores) if scores else None,
                    avg_score=(sum(scores) / len(scores)) if scores else None,
                    chunk_ids=[h.chunk_id for h in hit_refs],
                    hits=hit_refs,
                    generated_answer=answer_snapshot,
                )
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


def _sse_event(payload: dict[str, object]) -> str:
    return f"data: {json.dumps(payload)}\n\n"


@router.post("/stream")
async def stream_rag_answer(
    request: GenerateRequest,
    vector_store: VectorStore = Depends(get_vector_store),
    ollama: OllamaService = Depends(get_ollama_service),
) -> StreamingResponse:
    """Stream grounded RAG answer tokens and live activity status events via SSE."""
    query_text = request.query.strip()
    if not query_text:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Query text cannot be empty.",
        )

    target_store = resolve_collection_store(request.collection_name, vector_store)
    try:
        meta = target_store.get_collection(request.collection_name)
    except CollectionNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)
        ) from exc

    citations: list[CitationItem] = []
    if request.chunk_ids:
        records = target_store.get_collection_vectors(meta.collection_name)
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
            hits = target_store.query_vectors(
                collection_name=meta.collection_name,
                query_vector=embeddings[0],
                top_k=request.top_k,
            )
        except OllamaConnectionError as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)
            ) from exc
        except OllamaModelError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)
            ) from exc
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

    context_used = build_rag_context(citations)
    prompt = (
        f"Context chunks:\n\n{context_used}\n\n"
        f"Question: {query_text}\n\n"
        "Answer (citing chunk numbers like [1]):"
    )

    async def event_stream() -> AsyncIterator[str]:
        yield _sse_event(
            {
                "type": "status",
                "stage": "context",
                "message": f"Loaded {len(citations)} context chunk(s).",
            }
        )
        yield _sse_event(
            {
                "type": "status",
                "stage": "model",
                "message": f"Waiting for {request.llm_model} (loading / prompt eval)...",
            }
        )

        parts: list[str] = []
        started_generating = False
        request_start = time.monotonic()
        ttft_ms: int | None = None
        stats: dict[str, object] = {}

        try:
            async for ev in ollama.stream_generate_answer(
                model=request.llm_model,
                prompt=prompt,
                system=SYSTEM_PROMPT,
            ):
                if ev.get("type") == "token":
                    if not started_generating:
                        started_generating = True
                        ttft_ms = round((time.monotonic() - request_start) * 1000)
                        yield _sse_event(
                            {
                                "type": "status",
                                "stage": "generating",
                                "message": "Streaming response...",
                            }
                        )
                    token = str(ev.get("token", ""))
                    parts.append(token)
                    yield _sse_event({"type": "token", "token": token})
                elif ev.get("type") == "done":
                    raw_stats = ev.get("stats")
                    if isinstance(raw_stats, dict):
                        stats = raw_stats
        except (OllamaConnectionError, OllamaModelError) as exc:
            yield _sse_event({"type": "error", "detail": str(exc)})
            return

        total_ms = round((time.monotonic() - request_start) * 1000)
        stats["ttft_ms"] = ttft_ms
        if stats.get("total_duration_ms") is None:
            stats["total_duration_ms"] = total_ms
        gen_metrics = SearchHistoryGenerationMetrics(
            ttft_ms=ttft_ms,
            total_duration_ms=int(stats["total_duration_ms"])
            if isinstance(stats.get("total_duration_ms"), (int, float))
            else total_ms,
            eval_duration_ms=int(stats["eval_duration_ms"])
            if isinstance(stats.get("eval_duration_ms"), (int, float))
            else None,
            prompt_eval_count=int(stats["prompt_eval_count"])
            if isinstance(stats.get("prompt_eval_count"), (int, float))
            else None,
            eval_count=int(stats["eval_count"])
            if isinstance(stats.get("eval_count"), (int, float))
            else None,
            tokens_per_second=float(stats["tokens_per_second"])
            if isinstance(stats.get("tokens_per_second"), (int, float))
            else None,
        )

        answer = "".join(parts).strip()
        cited_indices = extract_valid_cited_indices(answer, len(citations))

        if request.record_history:
            score_by_id: dict[str, float] = {}
            hit_refs: list[SearchHistoryHitRef] = []
            if request.hits:
                hit_refs = [
                    SearchHistoryHitRef(
                        chunk_id=h.chunk_id,
                        rank=h.rank,
                        similarity_score=h.similarity_score,
                    )
                    for h in request.hits
                ]
                score_by_id = {h.chunk_id: h.similarity_score for h in request.hits}
            else:
                hit_refs = [
                    SearchHistoryHitRef(
                        chunk_id=c.chunk_id,
                        rank=c.rank,
                        similarity_score=c.similarity_score or 0.0,
                    )
                    for c in citations
                ]
                score_by_id = {
                    c.chunk_id: c.similarity_score
                    for c in citations
                    if c.similarity_score is not None
                }

            scores = [h.similarity_score for h in hit_refs]
            qp = (
                QueryPoint(
                    x=request.query_point.x,
                    y=request.query_point.y,
                    z=request.query_point.z,
                )
                if request.query_point is not None
                else None
            )
            answer_snapshot = SearchHistoryAnswerSnapshot(
                llm_model=request.llm_model,
                answer=answer,
                citations=[
                    SearchHistoryCitationRef(
                        citation_index=c.citation_index,
                        rank=c.rank,
                        chunk_id=c.chunk_id,
                        similarity_score=score_by_id.get(
                            c.chunk_id, c.similarity_score
                        ),
                    )
                    for c in citations
                ],
                cited_indices=cited_indices,
                metrics=gen_metrics,
            )
            attached = (
                _attach_answer_to_history(request.history_entry_id, answer_snapshot)
                if request.history_entry_id
                else False
            )
            if not attached:
                _record_history(
                    SearchHistoryEntry(
                        entry_id=f"hist-{uuid4().hex[:10]}",
                        created_at=datetime.now(timezone.utc).isoformat(),
                        query=query_text,
                        collection_name=meta.collection_name,
                        embedding_model=meta.embedding_model,
                        search_mode=request.search_mode,
                        hybrid_alpha=request.hybrid_alpha,
                        top_k=request.top_k,
                        min_similarity=request.min_similarity,
                        algorithm=request.algorithm,
                        dimensions=request.dimensions,
                        query_point=qp,
                        result_count=len(hit_refs),
                        top_score=max(scores) if scores else None,
                        avg_score=(sum(scores) / len(scores)) if scores else None,
                        chunk_ids=[h.chunk_id for h in hit_refs],
                        hits=hit_refs,
                        generated_answer=answer_snapshot,
                    )
                )

        result = GenerateResponse(
            collection_name=meta.collection_name,
            embedding_model=meta.embedding_model,
            llm_model=request.llm_model,
            query=query_text,
            answer=answer,
            context_used=context_used,
            citations=citations,
            cited_indices=cited_indices,
        )
        yield _sse_event(
            {
                "type": "done",
                "result": result.model_dump(),
                "stats": stats,
            }
        )

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )
