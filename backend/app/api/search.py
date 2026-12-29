"""
Semantic search endpoint: embeds query via Ollama, searches high-dimensional vectors,
and projects the query into the collection's existing 2D/3D coordinate space.
"""

from datetime import datetime, timezone
import json
import logging
from pathlib import Path
from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException, status

from app.config import settings
from app.api.embeddings import (
    get_ollama_service,
    get_vector_store,
    resolve_collection_store,
)
from app.api.vectors import get_vector_projector
from app.models.generation import CitationItem, GenerateResponse
from app.models.search import (
    HistoryReplayResponse,
    QueryPoint,
    SearchHistoryAnswerSnapshot,
    SearchHistoryEntry,
    SearchHistoryHitRef,
    SearchHistoryResponse,
    SearchRequest,
    SearchResponse,
    SearchResultItem,
)
from app.services.bm25 import compute_bm25_scores, normalize_scores
from app.services.rag_service import build_rag_context
from app.services.ollama_service import (
    OllamaConnectionError,
    OllamaModelError,
    OllamaService,
)
from app.vector_store.base import (
    CollectionNotFoundError,
    IncompatibleEmbeddingSpaceError,
    VectorSearchHit,
    VectorStore,
)
from app.visualisation.projector import VectorProjector

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/search", tags=["search"])

MAX_HISTORY_ENTRIES = 100


def _history_path() -> Path:
    return Path(settings.storage_dir).resolve() / "search_history.json"


def _load_history() -> list[SearchHistoryEntry]:
    path = _history_path()
    if not path.exists():
        return []
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, list):
            return []
        return [SearchHistoryEntry(**item) for item in raw]
    except (OSError, ValueError) as exc:
        logger.warning("Failed to read search history from %s: %s", path, exc)
        return []


def _save_history(entries: list[SearchHistoryEntry]) -> None:
    path = _history_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps([e.model_dump() for e in entries[:MAX_HISTORY_ENTRIES]], indent=2),
        encoding="utf-8",
    )


def _record_history(entry: SearchHistoryEntry) -> None:
    try:
        entries = _load_history()
        entries.insert(0, entry)
        _save_history(entries)
    except OSError as exc:
        logger.warning("Failed to persist search history entry: %s", exc)


def _attach_answer_to_history(
    entry_id: str,
    answer_snapshot: SearchHistoryAnswerSnapshot,
) -> bool:
    """Attach a RAG answer to an existing history entry only if it has no answer yet."""
    try:
        entries = _load_history()
        for entry in entries:
            if entry.entry_id == entry_id:
                if entry.generated_answer is not None:
                    return False
                entry.generated_answer = answer_snapshot
                _save_history(entries)
                return True
        return False
    except OSError as exc:
        logger.warning("Failed to update search history entry %s: %s", entry_id, exc)
        return False


@router.get("/history", response_model=SearchHistoryResponse)
async def get_search_history() -> SearchHistoryResponse:
    """List recent search queries (newest first)."""
    entries = _load_history()
    return SearchHistoryResponse(entries=entries, total=len(entries))


@router.get("/history/{entry_id}/replay", response_model=HistoryReplayResponse)
async def replay_search_history_entry(
    entry_id: str,
    vector_store: VectorStore = Depends(get_vector_store),
) -> HistoryReplayResponse:
    """Hydrate a saved history snapshot (and optional RAG answer) without re-searching."""
    entries = _load_history()
    entry = next((e for e in entries if e.entry_id == entry_id), None)
    if entry is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"History entry '{entry_id}' not found.",
        )

    if entry.query_point is None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="This older history entry does not include a saved query projection snapshot.",
        )

    target_store = resolve_collection_store(entry.collection_name, vector_store)
    try:
        records = target_store.get_collection_vectors(entry.collection_name)
    except CollectionNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Collection '{entry.collection_name}' no longer exists.",
        ) from exc

    records_by_id = {r.chunk_id: r for r in records}
    results: list[SearchResultItem] = []
    for hit in entry.hits:
        rec = records_by_id.get(hit.chunk_id)
        if rec is None:
            continue
        preview = rec.text[:180].replace("\n", " ") + (
            "..." if len(rec.text) > 180 else ""
        )
        results.append(
            SearchResultItem(
                rank=hit.rank,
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

    search_snapshot = SearchResponse(
        collection_name=entry.collection_name,
        embedding_model=entry.embedding_model,
        algorithm=entry.algorithm,
        dimensions=entry.dimensions,
        search_mode=entry.search_mode,
        hybrid_alpha=entry.hybrid_alpha,
        query=entry.query,
        query_point=entry.query_point,
        results=results,
        history_entry_id=entry.entry_id,
    )

    generated_snapshot: GenerateResponse | None = None
    if entry.generated_answer is not None:
        hydrated_citations: list[CitationItem] = []
        for cref in entry.generated_answer.citations:
            rec = records_by_id.get(cref.chunk_id)
            if rec is None:
                continue
            preview = rec.text[:180].replace("\n", " ") + (
                "..." if len(rec.text) > 180 else ""
            )
            hydrated_citations.append(
                CitationItem(
                    citation_index=cref.citation_index,
                    rank=cref.rank,
                    chunk_id=rec.chunk_id,
                    document_id=rec.document_id,
                    filename=rec.filename,
                    chunk_index=rec.chunk_index,
                    heading=rec.heading,
                    start_line=rec.start_line,
                    end_line=rec.end_line,
                    similarity_score=cref.similarity_score,
                    text_preview=preview,
                    text=rec.text,
                )
            )
        generated_snapshot = GenerateResponse(
            collection_name=entry.collection_name,
            embedding_model=entry.embedding_model,
            llm_model=entry.generated_answer.llm_model,
            query=entry.query,
            answer=entry.generated_answer.answer,
            context_used=build_rag_context(hydrated_citations),
            citations=hydrated_citations,
            cited_indices=entry.generated_answer.cited_indices,
        )

    return HistoryReplayResponse(
        search=search_snapshot,
        generated_answer=generated_snapshot,
        stats=entry.generated_answer.metrics if entry.generated_answer else None,
    )


@router.delete("/history/{entry_id}")
async def delete_search_history_entry(entry_id: str) -> dict[str, bool | str]:
    """Delete a single search history entry."""
    entries = _load_history()
    remaining = [e for e in entries if e.entry_id != entry_id]
    if len(remaining) == len(entries):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"History entry '{entry_id}' not found.",
        )
    _save_history(remaining)
    return {"deleted": True, "entry_id": entry_id}


@router.delete("/history")
async def clear_search_history() -> dict[str, bool]:
    """Clear all saved search history entries."""
    _save_history([])
    return {"cleared": True}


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

    target_store = resolve_collection_store(request.collection_name, vector_store)
    try:
        meta = target_store.get_collection(request.collection_name)
        records = target_store.get_collection_vectors(request.collection_name)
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

    allowed_docs = set(request.document_ids) if request.document_ids else None
    candidate_records = [
        r for r in records if allowed_docs is None or r.document_id in allowed_docs
    ]

    if request.search_mode == "bm25":
        raw_bm25 = compute_bm25_scores(
            query_text, [r.text for r in candidate_records]
        )
        norm_bm25 = normalize_scores(raw_bm25)
        scored = sorted(
            zip(candidate_records, norm_bm25),
            key=lambda pair: pair[1],
            reverse=True,
        )[: request.top_k]
        hits = [
            VectorSearchHit(record=rec, similarity_score=float(score))
            for rec, score in scored
        ]
    elif request.search_mode == "hybrid":
        # Fetch full vector ranking across candidate pool so both signals align per chunk_id
        try:
            vec_hits = target_store.query_vectors(
                collection_name=meta.collection_name,
                query_vector=query_vector,
                top_k=max(request.top_k, len(candidate_records)),
                document_ids=request.document_ids,
            )
        except IncompatibleEmbeddingSpaceError as exc:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT, detail=str(exc)
            ) from exc

        vec_score_by_id = {h.record.chunk_id: h.similarity_score for h in vec_hits}
        raw_bm25 = compute_bm25_scores(
            query_text, [r.text for r in candidate_records]
        )
        norm_bm25 = normalize_scores(raw_bm25)
        alpha = request.hybrid_alpha
        blended = [
            (
                rec,
                alpha * max(0.0, vec_score_by_id.get(rec.chunk_id, 0.0))
                + (1.0 - alpha) * bm25_s,
            )
            for rec, bm25_s in zip(candidate_records, norm_bm25)
        ]
        blended.sort(key=lambda pair: pair[1], reverse=True)
        hits = [
            VectorSearchHit(record=rec, similarity_score=float(score))
            for rec, score in blended[: request.top_k]
        ]
    else:
        try:
            hits = target_store.query_vectors(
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

    query_point = QueryPoint(x=qx, y=qy, z=qz)
    history_entry_id = f"hist-{uuid4().hex[:10]}"
    scores = [r.similarity_score for r in results]
    _record_history(
        SearchHistoryEntry(
            entry_id=history_entry_id,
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
            query_point=query_point,
            result_count=len(results),
            top_score=max(scores) if scores else None,
            avg_score=(sum(scores) / len(scores)) if scores else None,
            chunk_ids=[r.chunk_id for r in results],
            hits=[
                SearchHistoryHitRef(
                    chunk_id=r.chunk_id,
                    rank=r.rank,
                    similarity_score=r.similarity_score,
                )
                for r in results
            ],
        )
    )

    return SearchResponse(
        collection_name=meta.collection_name,
        embedding_model=meta.embedding_model,
        algorithm=request.algorithm,
        dimensions=request.dimensions,
        search_mode=request.search_mode,
        hybrid_alpha=request.hybrid_alpha,
        query=query_text,
        query_point=query_point,
        results=results,
        history_entry_id=history_entry_id,
    )
