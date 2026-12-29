"""
Experiment creation, listing, deletion, and side-by-side comparison endpoints.
"""

from fastapi import APIRouter, Depends, HTTPException, status

from app.api.documents import get_document_service
from app.api.embeddings import get_ollama_service, get_vector_store
from app.models.experiment import (
    DeleteExperimentResponse,
    ExperimentCompareRequest,
    ExperimentCompareResponse,
    ExperimentCreateRequest,
    ExperimentListResponse,
    ExperimentRecord,
)
from app.services.document_service import DocumentNotFoundError, DocumentService
from app.services.experiment_service import (
    ExperimentNotFoundError,
    ExperimentService,
    ExperimentValidationError,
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

router = APIRouter(prefix="/api/experiments", tags=["experiments"])


def get_experiment_service() -> ExperimentService:
    """Dependency provider for ExperimentService."""
    return ExperimentService()


@router.post("", response_model=ExperimentRecord, status_code=status.HTTP_201_CREATED)
async def create_experiment(
    request: ExperimentCreateRequest,
    exp_service: ExperimentService = Depends(get_experiment_service),
    doc_service: DocumentService = Depends(get_document_service),
    ollama: OllamaService = Depends(get_ollama_service),
    vector_store: VectorStore = Depends(get_vector_store),
) -> ExperimentRecord:
    """Create and index a new RAG experiment with its own isolated collection."""
    try:
        return await exp_service.create_experiment(
            request=request,
            doc_service=doc_service,
            ollama=ollama,
            vector_store=vector_store,
        )
    except DocumentNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)
        ) from exc
    except ExperimentValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)
        ) from exc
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


@router.get("", response_model=ExperimentListResponse)
async def list_experiments(
    exp_service: ExperimentService = Depends(get_experiment_service),
) -> ExperimentListResponse:
    """List all persisted experiments."""
    experiments = exp_service.list_experiments()
    return ExperimentListResponse(experiments=experiments, total=len(experiments))


@router.get("/{experiment_id}", response_model=ExperimentRecord)
async def get_experiment(
    experiment_id: str,
    exp_service: ExperimentService = Depends(get_experiment_service),
) -> ExperimentRecord:
    """Fetch a single experiment record by ID."""
    try:
        return exp_service.get_experiment(experiment_id)
    except ExperimentNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)
        ) from exc


@router.delete("/{experiment_id}", response_model=DeleteExperimentResponse)
async def delete_experiment(
    experiment_id: str,
    exp_service: ExperimentService = Depends(get_experiment_service),
    vector_store: VectorStore = Depends(get_vector_store),
) -> DeleteExperimentResponse:
    """Delete an experiment and its isolated vector collection."""
    try:
        exp_service.delete_experiment(experiment_id, vector_store=vector_store)
    except ExperimentNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)
        ) from exc
    return DeleteExperimentResponse(deleted=True, experiment_id=experiment_id)


@router.post("/compare", response_model=ExperimentCompareResponse)
async def compare_experiments(
    request: ExperimentCompareRequest,
    exp_service: ExperimentService = Depends(get_experiment_service),
    ollama: OllamaService = Depends(get_ollama_service),
    vector_store: VectorStore = Depends(get_vector_store),
) -> ExperimentCompareResponse:
    """Run a query across 2–4 experiments and return side-by-side retrieval results."""
    try:
        entries = await exp_service.compare_experiments(
            experiment_ids=request.experiment_ids,
            collection_names=request.collection_names,
            targets=request.targets,
            query=request.query,
            top_k=request.top_k,
            ollama=ollama,
            vector_store=vector_store,
            llm_model=request.llm_model,
        )
    except (ExperimentNotFoundError, CollectionNotFoundError) as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)
        ) from exc
    except ExperimentValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)
        ) from exc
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

    return ExperimentCompareResponse(query=request.query.strip(), entries=entries)
