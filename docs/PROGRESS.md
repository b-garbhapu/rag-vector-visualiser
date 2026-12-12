# RAG Vector Visualiser — Progress & Handoff

**Reference spec:** `docs/DESIGN.md`  
**Workflow & learning preferences:** `AGENTS.md` (step-by-step, explain what was done and how it works after each task).

---

## Completed Phases (Phases 1–7)

### Phase 1: Foundation
- **Files:** `.gitignore`, `backend/requirements.txt`, `backend/app/config.py`, `backend/app/main.py`, `backend/app/api/health.py`
- **Endpoints:** `GET /api/health`, `GET /api/ollama/status`
- **Frontend:** React + TypeScript (`strict: true`) + Vite + Tailwind CSS + TanStack Query (`frontend/src/layouts/AppShell.tsx`, `frontend/src/pages/OverviewPage.tsx`, `frontend/src/services/api.ts`, `frontend/src/types/api.ts`)
- **Tests:** `tests/backend/test_health.py`

### Phase 2: Document Ingestion & Chunking
- **Files:** `backend/app/services/markdown_parser.py`, `backend/app/services/chunking_strategies.py` (`fixed_size`, `markdown_aware`, `markdown_recursive`), `backend/app/models/document.py`, `backend/app/services/document_service.py`, `backend/app/api/documents.py`
- **Endpoints:** `POST /api/documents/upload`, `GET /api/documents`, `GET /api/documents/{document_id}`, `GET /api/documents/{document_id}/chunks`, `DELETE /api/documents/{document_id}`
- **Storage:** Raw `.md` files in `storage/documents/`, metadata + chunks JSON in `storage/metadata/`
- **Frontend:** `frontend/src/pages/DocumentsPage.tsx` (upload `.md`, choose strategy/tokens/overlap, inspect chunks, delete)
- **Sample test files:** `samples/rag-architecture.md`, `samples/vector-databases.md`, `samples/local-llm-guide.md`, `samples/harry-potter-highlights.md`, `samples/harry-potter-chapters.md`
- **Tests:** `tests/backend/test_chunking.py`, `tests/backend/test_documents.py`

### Phase 3: Embeddings & Vector Storage
- **Files:** `backend/app/models/embedding.py`, `backend/app/services/ollama_service.py`, `backend/app/vector_store/base.py` (abstract `VectorStore` interface), `backend/app/vector_store/local_store.py` (`LocalNumpyVectorStore`), `backend/app/api/embeddings.py`
- **Endpoints:** `GET /api/embeddings/models`, `POST /api/embeddings/generate`, `GET /api/embeddings/collections`, `DELETE /api/embeddings/collections/{collection_name}`
- **Storage:** High-dimensional vectors (`.npy`) + aligned chunk/model metadata (`.json`) under `storage/vectors/`, enforcing model & dimension compatibility (`409 Conflict` on mismatch)
- **Frontend:** `frontend/src/pages/ModelsPage.tsx` (dynamic Ollama model discovery, batch embedding generation, collection management)
- **Tests:** `tests/backend/test_ollama_embeddings.py`, `tests/backend/test_vector_store.py`

### Phase 4: Vector Visualisation
- **Files:** `backend/app/models/vector.py`, `backend/app/visualisation/projector.py` (`VectorProjector` with PCA & UMAP, `joblib` projection cache under `storage/vectors/projections/`, and `transform_query()` ready for Phase 5), `backend/app/api/vectors.py`
- **Endpoints:** `GET /api/vectors/projection`, `POST /api/vectors/projection`, `GET /api/vectors/{chunk_id}`
- **Frontend:** `frontend/src/components/VectorPlot.tsx` (Plotly.js 2D/3D scatter plot with distinct per-axis configs & stable `uirevision` panning, luminous aura layers, 3D depth grid & hover spikes, custom floating HUD controls, rich escaped tooltips, and consistent doc color mapping), `frontend/src/pages/VectorExplorerPage.tsx`
- **Tests:** `tests/backend/test_projection.py`

### Phase 5: Semantic Search & Query Highlighting
- **Files:** `backend/app/models/search.py`, `backend/app/api/search.py`, registered in `backend/app/main.py`
- **Endpoints:** `POST /api/search` (embeds query with collection's `embedding_model`, ranks original high-dimensional vectors via `VectorStore.query_vectors()`, projects query into existing 2D/3D space via `VectorProjector.transform_query()`)
- **Frontend:** Extended `frontend/src/components/VectorPlot.tsx` (query diamond marker, Top 3 emerald / 4+ amber / muted grey highlighting, dotted connector rays to Top 3), added `frontend/src/pages/SemanticSearchPage.tsx` with synchronised Retrieval Inspector, wired in `frontend/src/App.tsx`
- **Tests:** `tests/backend/test_search.py`

### Phase 6: RAG Answer Generation
- **Files:** `backend/app/services/ollama_service.py` (`generate_answer` via `/api/generate`), `backend/app/models/generation.py`, `backend/app/api/generation.py`, registered in `backend/app/main.py`
- **Endpoints:** `POST /api/generate` (constructs numbered context from retrieved chunks, enforces strict citation grounding without inventing sources, exposes exact `context_used`)
- **Frontend:** `frontend/src/pages/SemanticSearchPage.tsx` (dynamic Ollama LLM selector, **Generate Answer** action, **RAG Answer** inspector tab with clickable source citations synced to `VectorPlot`, and expandable context inspector)
- **Tests:** `tests/backend/test_generation.py`

### Phase 7: Experiments & Comparisons
- **Files:** `backend/app/config.py` (`experiments_dir`), `backend/app/services/document_service.py` (`get_document_text`), `backend/app/services/rag_service.py` (shared grounded RAG synthesis helper), `backend/app/models/experiment.py`, `backend/app/services/experiment_service.py`, `backend/app/api/experiments.py`, registered in `backend/app/main.py`
- **Endpoints:** `POST /api/experiments`, `GET /api/experiments`, `GET /api/experiments/{experiment_id}`, `DELETE /api/experiments/{experiment_id}`, `POST /api/experiments/compare` (supports optional `llm_model` to generate grounded answers per compared experiment)
- **Storage:** Experiment metadata persisted in `storage/experiments/` with isolated vector collections (`exp_{experiment_id}`) so incompatible chunkings and embedding models never mix
- **Frontend:** `frontend/src/pages/ExperimentsPage.tsx` (create experiments over existing documents, select 2–4 experiments, compare retrieval rankings, similarity scores, and optional grounded LLM answers + context side by side), wired in `frontend/src/App.tsx`
- **Tests:** `tests/backend/test_experiments.py`

---

## Verification & Local Commands
- **Backend tests:** `backend\.venv\Scripts\python.exe -m pytest tests\backend -v` (34 passed)
- **Frontend build:** `npm --prefix frontend run build` (`tsc -b && vite build` passed)
- **Run backend:** `backend\.venv\Scripts\python.exe -m uvicorn app.main:app --app-dir backend --reload --port 8000`
- **Run frontend:** `npm --prefix frontend run dev` (serves at `http://localhost:5173/`, proxies `/api` to `http://127.0.0.1:8000`)

---

## Completed Enhancements & Remaining Optional Gaps
- **Settings & Runtime Config (Completed):** `GET /api/config` & `PATCH /api/config` (`backend/app/api/config.py`), live `frontend/src/pages/SettingsPage.tsx` (zero placeholder pages remaining in navigation), tested in `tests/backend/test_config.py`
- **Vector Explorer Clusters, Shapes & Neighbours (Completed):** High-dimensional K-means clustering (`cluster_id` in `projector.py`), Top 5 high-dimensional cosine `neighbors` in `GET /api/vectors/{chunk_id}`, `Doc / Cluster / Section` colour-mode toggle + 27 ordered per-document marker shapes (`frontend/src/constants/shapes.ts`, `DocShapeIcon.tsx`, `VectorPlot.tsx`), auto-invalidated `['projection']` cache on embedding generation/deletion (`ModelsPage.tsx`), and clickable Nearest Neighbours in Selected Vector inspection
- **Per-Document Collection Removal & Collection Mode Toggle (Completed):** `VectorStore.delete_document_vectors()` (`base.py`, `local_store.py`), `DELETE /api/embeddings/collections/{collection_name}/documents/{document_id}` (`embeddings.py`), `create_new_collection` option on `POST /api/embeddings/generate`, projection cache invalidation (`VectorProjector.invalidate_collection()`), and per-document `×` removal pills + **Append / New separate collection** toggle in `ModelsPage.tsx`
- **Remaining Optional Enhancements:** `GET /api/search/history`, ChromaDB/Qdrant `VectorStore` adapter, root `README.md`, and frontend tests
