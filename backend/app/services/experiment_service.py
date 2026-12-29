"""
Experiment persistence and orchestration service.
Allows creating isolated, reproducible RAG experiments over the same source documents
with different chunking strategies and embedding models, and comparing retrieval results.
"""

from datetime import datetime, timezone
import json
import logging
from pathlib import Path
from uuid import uuid4

from app.config import settings
from app.models.experiment import (
    ComparisonTarget,
    ExperimentComparisonEntry,
    ExperimentCreateRequest,
    ExperimentRecord,
)
from app.models.generation import CitationItem, GenerateResponse
from app.models.search import SearchResultItem
from app.services.bm25 import compute_bm25_scores, normalize_scores
from app.services.chunking_strategies import (
    get_chunking_strategy,
    semantic_chunk_text,
)
from app.services.document_service import DocumentService
from app.services.ollama_service import OllamaService
from app.services.rag_service import synthesize_grounded_answer
from app.vector_store.base import (
    CollectionNotFoundError,
    StoredVectorRecord,
    VectorStore,
)

logger = logging.getLogger(__name__)

EMBED_BATCH_SIZE = 32


class ExperimentNotFoundError(FileNotFoundError):
    """Raised when a requested experiment_id does not exist."""


class ExperimentValidationError(ValueError):
    """Raised when experiment creation or comparison inputs are invalid."""


class ExperimentService:
    """Manages experiment indexing, storage, deletion, and side-by-side comparison."""

    def __init__(self, experiments_dir: Path | None = None):
        self.experiments_dir = Path(experiments_dir or settings.experiments_dir).resolve()

    def _ensure_dir(self) -> None:
        self.experiments_dir.mkdir(parents=True, exist_ok=True)

    def _record_path(self, experiment_id: str) -> Path:
        safe_id = Path(experiment_id).name
        return self.experiments_dir / f"{safe_id}.json"

    async def create_experiment(
        self,
        request: ExperimentCreateRequest,
        doc_service: DocumentService,
        ollama: OllamaService,
        vector_store: VectorStore,
    ) -> ExperimentRecord:
        """Chunk selected source documents, embed with the chosen model, and persist."""
        name = request.name.strip()
        if not name:
            raise ExperimentValidationError("Experiment name cannot be empty.")

        target_doc_ids = request.document_ids
        if not target_doc_ids:
            target_doc_ids = [doc.document_id for doc in doc_service.list_documents()]

        if not target_doc_ids:
            raise ExperimentValidationError(
                "No documents available. Upload at least one Markdown file first."
            )

        use_semantic = request.chunking_strategy == "semantic"
        chunker = None
        if not use_semantic:
            try:
                chunker = get_chunking_strategy(
                    strategy_name=request.chunking_strategy,
                    min_tokens=request.min_tokens,
                    max_tokens=request.max_tokens,
                    overlap=request.overlap,
                )
            except ValueError as exc:
                raise ExperimentValidationError(str(exc)) from exc

        experiment_id = f"exp-{uuid4().hex[:10]}"
        collection_name = experiment_id.replace("-", "_")

        filenames: list[str] = []
        staged_chunks: list[dict] = []
        for doc_id in target_doc_ids:
            doc_meta, raw_text = doc_service.get_document_text(doc_id)
            filenames.append(doc_meta.filename)
            if use_semantic:
                raw_chunks = await semantic_chunk_text(
                    markdown_content=raw_text,
                    ollama=ollama,
                    embedding_model=request.embedding_model,
                    min_tokens=request.min_tokens,
                    max_tokens=request.max_tokens,
                    overlap=request.overlap,
                )
            else:
                assert chunker is not None
                raw_chunks = chunker.chunk(raw_text)
            for item in raw_chunks:
                staged_chunks.append(
                    {
                        "chunk_id": f"{experiment_id}-{doc_id}-c{item['chunk_index']:04d}",
                        "document_id": doc_id,
                        "filename": doc_meta.filename,
                        **item,
                    }
                )

        if not staged_chunks:
            raise ExperimentValidationError(
                "Selected documents produced zero chunks with this configuration."
            )

        vectors: list[list[float]] = []
        for start in range(0, len(staged_chunks), EMBED_BATCH_SIZE):
            batch_texts = [
                c["text"] for c in staged_chunks[start : start + EMBED_BATCH_SIZE]
            ]
            vectors.extend(await ollama.embed_texts(request.embedding_model, batch_texts))

        records = [
            StoredVectorRecord(
                chunk_id=chunk["chunk_id"],
                document_id=chunk["document_id"],
                filename=chunk["filename"],
                chunk_index=chunk["chunk_index"],
                heading=chunk["heading"],
                start_line=chunk["start_line"],
                end_line=chunk["end_line"],
                embedding_model=request.embedding_model,
                chunking_strategy=request.chunking_strategy,
                text=chunk["text"],
                vector=vec,
            )
            for chunk, vec in zip(staged_chunks, vectors)
        ]

        collection_meta = vector_store.upsert_vectors(
            collection_name=collection_name,
            embedding_model=request.embedding_model,
            records=records,
        )

        record = ExperimentRecord(
            experiment_id=experiment_id,
            name=name,
            description=request.description.strip(),
            created_at=datetime.now(timezone.utc).isoformat(),
            document_ids=target_doc_ids,
            filenames=filenames,
            chunking_strategy=request.chunking_strategy,
            min_tokens=request.min_tokens,
            max_tokens=request.max_tokens,
            overlap=request.overlap,
            chunk_count=len(records),
            embedding_model=request.embedding_model,
            embedding_dimensions=collection_meta.dimensions,
            collection_name=collection_meta.collection_name,
            projection_algorithm=request.projection_algorithm,
            top_k=request.top_k,
        )

        self._ensure_dir()
        self._record_path(experiment_id).write_text(
            json.dumps(record.model_dump(), indent=2), encoding="utf-8"
        )
        logger.info(
            "Created experiment '%s' (%s) using %s / %s (%d chunks)",
            record.name,
            record.experiment_id,
            record.chunking_strategy,
            record.embedding_model,
            record.chunk_count,
        )
        return record

    def list_experiments(self) -> list[ExperimentRecord]:
        """Return all stored experiments, newest first."""
        if not self.experiments_dir.exists():
            return []

        items: list[ExperimentRecord] = []
        for path in self.experiments_dir.glob("*.json"):
            payload = json.loads(path.read_text(encoding="utf-8"))
            items.append(ExperimentRecord(**payload))

        items.sort(key=lambda e: e.created_at, reverse=True)
        return items

    def get_experiment(self, experiment_id: str) -> ExperimentRecord:
        """Return a single persisted experiment record."""
        path = self._record_path(experiment_id)
        if not path.exists():
            raise ExperimentNotFoundError(f"Experiment '{experiment_id}' not found.")
        payload = json.loads(path.read_text(encoding="utf-8"))
        return ExperimentRecord(**payload)

    def delete_experiment(self, experiment_id: str, vector_store: VectorStore) -> None:
        """Delete an experiment record and its isolated vector collection."""
        record = self.get_experiment(experiment_id)
        try:
            vector_store.delete_collection(record.collection_name)
        except CollectionNotFoundError:
            pass
        path = self._record_path(experiment_id)
        if path.exists():
            path.unlink()
        logger.info("Deleted experiment %s", experiment_id)

    async def compare_experiments(
        self,
        experiment_ids: list[str],
        query: str,
        top_k: int | None,
        ollama: OllamaService,
        vector_store: VectorStore,
        llm_model: str | None = None,
        collection_names: list[str] | None = None,
        targets: list[ComparisonTarget] | None = None,
    ) -> list[ExperimentComparisonEntry]:
        """Run the same query across multiple experiments and/or (collection, mode) targets."""
        query_text = query.strip()
        if not query_text:
            raise ExperimentValidationError("Comparison query cannot be empty.")

        unique_ids = list(dict.fromkeys(experiment_ids))
        resolved_targets: list[ComparisonTarget] = list(targets or [])
        for col_name in dict.fromkeys(collection_names or []):
            resolved_targets.append(
                ComparisonTarget(collection_name=col_name, search_mode="vector")
            )

        total_targets = len(unique_ids) + len(resolved_targets)
        if total_targets < 2:
            raise ExperimentValidationError(
                "Select at least 2 items (collections/modes or experiments) to compare."
            )
        if total_targets > 4:
            raise ExperimentValidationError(
                "Compare at most 4 items at a time."
            )

        experiments = [self.get_experiment(eid) for eid in unique_ids]
        modes_by_exp_id: dict[str, tuple[str, float]] = {
            exp.experiment_id: ("vector", 0.7) for exp in experiments
        }

        # Wrap read-only existing collections as lightweight ExperimentRecord views for comparison
        from app.api.embeddings import resolve_collection_store

        stores_by_exp_id: dict[str, VectorStore] = {}
        for target in resolved_targets:
            col_name = target.collection_name
            col_store = resolve_collection_store(col_name, vector_store)
            meta = col_store.get_collection(col_name)
            try:
                recs = col_store.get_collection_vectors(col_name)
                strategies = sorted({r.chunking_strategy for r in recs if r.chunking_strategy})
                if len(strategies) == 1:
                    col_strategy = strategies[0]
                elif len(strategies) > 1:
                    col_strategy = f"mixed ({', '.join(strategies)})"
                else:
                    col_strategy = "unknown"
            except Exception:
                col_strategy = "existing_collection"

            exp_key = f"col:{meta.vector_backend}:{meta.collection_name}:{target.search_mode}"
            stores_by_exp_id[exp_key] = col_store
            modes_by_exp_id[exp_key] = (target.search_mode, target.hybrid_alpha)
            experiments.append(
                ExperimentRecord(
                    experiment_id=exp_key,
                    name=meta.collection_name,
                    description="Existing vector collection (read-only comparison)",
                    created_at=meta.created_at,
                    document_ids=meta.document_ids,
                    filenames=[],
                    chunking_strategy=col_strategy,
                    min_tokens=0,
                    max_tokens=0,
                    overlap=0,
                    chunk_count=meta.vector_count,
                    embedding_model=meta.embedding_model,
                    embedding_dimensions=meta.dimensions,
                    collection_name=meta.collection_name,
                    vector_backend=meta.vector_backend,
                    projection_algorithm="pca",
                    top_k=top_k or 5,
                )
            )

        # Embed once per distinct embedding model for targets that need vectors (vector/hybrid)
        query_vectors_by_model: dict[str, list[float]] = {}
        for exp in experiments:
            mode, _ = modes_by_exp_id.get(exp.experiment_id, ("vector", 0.7))
            if mode == "bm25":
                continue
            if exp.embedding_model not in query_vectors_by_model:
                vecs = await ollama.embed_texts(exp.embedding_model, [query_text])
                query_vectors_by_model[exp.embedding_model] = vecs[0]

        entries: list[ExperimentComparisonEntry] = []
        for exp in experiments:
            k = top_k if top_k is not None else exp.top_k
            exp_store = stores_by_exp_id.get(exp.experiment_id, vector_store)
            mode, alpha = modes_by_exp_id.get(exp.experiment_id, ("vector", 0.7))

            if mode == "bm25":
                all_recs = exp_store.get_collection_vectors(exp.collection_name)
                raw_bm25 = compute_bm25_scores(query_text, [r.text for r in all_recs])
                norm_bm25 = normalize_scores(raw_bm25)
                scored = sorted(
                    zip(all_recs, norm_bm25),
                    key=lambda pair: pair[1],
                    reverse=True,
                )[:k]
                from app.vector_store.base import VectorSearchHit

                hits = [
                    VectorSearchHit(record=rec, similarity_score=float(s))
                    for rec, s in scored
                ]
            elif mode == "hybrid":
                all_recs = exp_store.get_collection_vectors(exp.collection_name)
                vec_hits = exp_store.query_vectors(
                    collection_name=exp.collection_name,
                    query_vector=query_vectors_by_model[exp.embedding_model],
                    top_k=max(k, len(all_recs)),
                )
                vec_score_by_id = {h.record.chunk_id: h.similarity_score for h in vec_hits}
                raw_bm25 = compute_bm25_scores(query_text, [r.text for r in all_recs])
                norm_bm25 = normalize_scores(raw_bm25)
                blended = [
                    (
                        rec,
                        alpha * max(0.0, vec_score_by_id.get(rec.chunk_id, 0.0))
                        + (1.0 - alpha) * bm25_s,
                    )
                    for rec, bm25_s in zip(all_recs, norm_bm25)
                ]
                blended.sort(key=lambda pair: pair[1], reverse=True)
                from app.vector_store.base import VectorSearchHit

                hits = [
                    VectorSearchHit(record=rec, similarity_score=float(s))
                    for rec, s in blended[:k]
                ]
            else:
                hits = exp_store.query_vectors(
                    collection_name=exp.collection_name,
                    query_vector=query_vectors_by_model[exp.embedding_model],
                    top_k=k,
                )
            results: list[SearchResultItem] = []
            for rank_idx, hit in enumerate(hits, start=1):
                rec = hit.record
                preview = rec.text[:180].replace("\n", " ") + (
                    "..." if len(rec.text) > 180 else ""
                )
                results.append(
                    SearchResultItem(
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

            scores = [r.similarity_score for r in results]
            generated_answer: GenerateResponse | None = None
            clean_llm = llm_model.strip() if llm_model else ""
            if clean_llm and results:
                citations = [
                    CitationItem(
                        citation_index=r.rank,
                        rank=r.rank,
                        chunk_id=r.chunk_id,
                        document_id=r.document_id,
                        filename=r.filename,
                        chunk_index=r.chunk_index,
                        heading=r.heading,
                        start_line=r.start_line,
                        end_line=r.end_line,
                        similarity_score=r.similarity_score,
                        text_preview=r.text_preview,
                        text=r.text,
                    )
                    for r in results
                ]
                answer, context_used, cited_indices = await synthesize_grounded_answer(
                    query=query_text,
                    citations=citations,
                    llm_model=clean_llm,
                    ollama=ollama,
                )
                generated_answer = GenerateResponse(
                    collection_name=exp.collection_name,
                    embedding_model=exp.embedding_model,
                    llm_model=clean_llm,
                    query=query_text,
                    answer=answer,
                    context_used=context_used,
                    citations=citations,
                    cited_indices=cited_indices,
                )

            entries.append(
                ExperimentComparisonEntry(
                    experiment=exp,
                    results=results,
                    search_mode=mode,  # type: ignore[arg-type]
                    top_score=max(scores) if scores else None,
                    avg_score=(sum(scores) / len(scores)) if scores else None,
                    generated_answer=generated_answer,
                )
            )

        return entries
