"""
Vector projection (PCA/UMAP) and point-inspection endpoints.
"""

from fastapi import APIRouter, Depends, HTTPException, Query, status

from app.api.embeddings import get_vector_store, resolve_collection_store
from app.models.vector import (
    NeighborChunkItem,
    ProjectionAlgorithm,
    ProjectionRequest,
    ProjectionResponse,
    VectorChunkDetailResponse,
)
from app.vector_store.base import CollectionNotFoundError, VectorStore
from app.visualisation.projector import VectorProjector

router = APIRouter(prefix="/api/vectors", tags=["vectors"])


def get_vector_projector() -> VectorProjector:
    """Dependency provider for VectorProjector."""
    return VectorProjector()


def _compute_projection(
    collection_name: str,
    algorithm: ProjectionAlgorithm,
    dimensions: int,
    force_recompute: bool,
    vector_store: VectorStore,
    projector: VectorProjector,
) -> ProjectionResponse:
    target_store = resolve_collection_store(collection_name, vector_store)
    try:
        meta = target_store.get_collection(collection_name)
        records = target_store.get_collection_vectors(collection_name)
    except CollectionNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc

    points = projector.project_collection(
        collection_name=meta.collection_name,
        records=records,
        algorithm=algorithm,
        dimensions=dimensions,
        force_recompute=force_recompute,
    )
    return ProjectionResponse(
        collection_name=meta.collection_name,
        embedding_model=meta.embedding_model,
        original_dimensions=meta.dimensions,
        algorithm=algorithm,
        dimensions=dimensions,
        point_count=len(points),
        points=points,
    )


@router.get("/projection", response_model=ProjectionResponse)
async def get_projection(
    collection_name: str = Query(...),
    algorithm: ProjectionAlgorithm = Query("pca"),
    dimensions: int = Query(2, ge=2, le=3),
    force_recompute: bool = Query(False),
    vector_store: VectorStore = Depends(get_vector_store),
    projector: VectorProjector = Depends(get_vector_projector),
) -> ProjectionResponse:
    """Return 2D or 3D projected coordinates for all vectors in a collection."""
    return _compute_projection(
        collection_name=collection_name,
        algorithm=algorithm,
        dimensions=dimensions,
        force_recompute=force_recompute,
        vector_store=vector_store,
        projector=projector,
    )


@router.post("/projection", response_model=ProjectionResponse)
async def create_projection(
    request: ProjectionRequest,
    vector_store: VectorStore = Depends(get_vector_store),
    projector: VectorProjector = Depends(get_vector_projector),
) -> ProjectionResponse:
    """Compute (or load cached) 2D or 3D projection for a collection."""
    return _compute_projection(
        collection_name=request.collection_name,
        algorithm=request.algorithm,
        dimensions=request.dimensions,
        force_recompute=request.force_recompute,
        vector_store=vector_store,
        projector=projector,
    )


@router.get("/{chunk_id}", response_model=VectorChunkDetailResponse)
async def get_vector_chunk_detail(
    chunk_id: str,
    collection_name: str = Query(...),
    vector_store: VectorStore = Depends(get_vector_store),
) -> VectorChunkDetailResponse:
    """Return full chunk text and metadata for a selected point in a collection."""
    target_store = resolve_collection_store(collection_name, vector_store)
    try:
        meta = target_store.get_collection(collection_name)
        records = target_store.get_collection_vectors(collection_name)
    except CollectionNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc

    target = next((rec for rec in records if rec.chunk_id == chunk_id), None)
    if target is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Chunk '{chunk_id}' not found in collection '{collection_name}'.",
        )

    hits = target_store.query_vectors(
        collection_name=collection_name,
        query_vector=target.vector,
        top_k=6,
    )
    neighbors: list[NeighborChunkItem] = []
    for hit in hits:
        rec = hit.record
        if rec.chunk_id == target.chunk_id:
            continue
        preview = rec.text[:140].replace("\n", " ") + (
            "..." if len(rec.text) > 140 else ""
        )
        neighbors.append(
            NeighborChunkItem(
                chunk_id=rec.chunk_id,
                document_id=rec.document_id,
                filename=rec.filename,
                chunk_index=rec.chunk_index,
                heading=rec.heading,
                start_line=rec.start_line,
                end_line=rec.end_line,
                similarity_score=hit.similarity_score,
                text_preview=preview,
            )
        )
        if len(neighbors) >= 5:
            break

    return VectorChunkDetailResponse(
        chunk_id=target.chunk_id,
        document_id=target.document_id,
        filename=target.filename,
        chunk_index=target.chunk_index,
        heading=target.heading,
        start_line=target.start_line,
        end_line=target.end_line,
        embedding_model=target.embedding_model,
        original_dimensions=meta.dimensions,
        chunking_strategy=target.chunking_strategy,
        text=target.text,
        neighbors=neighbors,
    )
