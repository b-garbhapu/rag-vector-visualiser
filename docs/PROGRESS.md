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
- **Quick restart (Windows):** `.\restart.ps1` (`--all` default, `--be`, `--fe`, `--stop`, `--help`) — kills stale `uvicorn` process trees/orphaned workers and prints all local URLs.
- **Backend tests:** `backend\.venv\Scripts\python.exe -m pytest tests\backend -v`
- **Frontend build:** `npm --prefix frontend run build` (`tsc -b && vite build`)
- **Run backend manually:** `backend\.venv\Scripts\python.exe -m uvicorn app.main:app --app-dir backend --reload --port 8000`
- **Run frontend manually:** `npm --prefix frontend run dev` (serves at `http://localhost:5173/`, proxies `/api` to `http://127.0.0.1:8000`)

---

## Completed Enhancements
- **Settings & Runtime Config:** `GET /api/config` & `PATCH /api/config` (`backend/app/api/config.py`), live `frontend/src/pages/SettingsPage.tsx` (zero placeholder pages remaining in navigation), tested in `tests/backend/test_config.py`
- **Vector Explorer Clusters, Shapes & Neighbours:** High-dimensional K-means clustering (`cluster_id` in `projector.py`), Top 5 high-dimensional cosine `neighbors` in `GET /api/vectors/{chunk_id}`, `Doc / Cluster / Section` colour-mode toggle + 27 ordered per-document marker shapes (`frontend/src/constants/shapes.ts`, `DocShapeIcon.tsx`, `VectorPlot.tsx`), auto-invalidated `['projection']` cache on embedding generation/deletion (`ModelsPage.tsx`), and clickable Nearest Neighbours in Selected Vector inspection
- **Per-Document Collection Removal & Collection Mode Toggle:** `VectorStore.delete_document_vectors()` (`base.py`, `local_store.py`), `DELETE /api/embeddings/collections/{collection_name}/documents/{document_id}` (`embeddings.py`), `create_new_collection` option on `POST /api/embeddings/generate`, projection cache invalidation (`VectorProjector.invalidate_collection()`), and per-document `×` removal pills + **Append / New separate collection** toggle in `ModelsPage.tsx`
- **Dynamic Ollama Model Capability Discovery:** `OllamaService.list_models()` calls `/api/show` concurrently (`asyncio.gather`) to expose `capabilities`, `supports_embedding`, and `supports_completion` without hardcoded model names; UI dropdowns filter cleanly (`embedding` vs `llm`, with `Unclassified` fallback) via `frontend/src/utils/models.ts`; **Models & Embeddings** includes an `All | Embedding | LLM` filter bar (`ModelsPage.tsx`); tested in `tests/backend/test_ollama_embeddings.py`
- **ChromaDB Vector Store & HNSW Tuning:** Embedded persistent `ChromaVectorStore` (`backend/app/vector_store/chroma_store.py`, stored under `storage/chroma/` with `hnsw:space: "cosine"`), live **Local NumPy / ChromaDB** switch in **Settings**, and configurable `hnsw:search_ef`, `hnsw:construction_ef`, and `hnsw:M` knobs; tested in `tests/backend/test_chroma_store.py` & `tests/backend/test_config.py`
- **Additional Pure-Text Chunking Strategies:** Added `sentence_window`, `contextual_headers`, and `parent_child` alongside `markdown_recursive`, `markdown_aware`, and `fixed_size` in `chunking_strategies.py`, `experiment.py`, `DocumentsPage.tsx`, and `ExperimentsPage.tsx`; tested in `tests/backend/test_chunking.py`
- **Interactive Architecture Explorer & Editable Mini-Wiki:** Added `ArchitectureDiagram.tsx` (two switchable flows, stable inspector height, live node counts, `Why / Why Not` design decisions, separated System-Wide Decisions), hover popover for discovered Ollama models on `OverviewPage.tsx`, local JSON-backed `/api/wiki` CRUD API (`backend/app/api/wiki.py`, `storage/wiki_terms.json`), auto-detected clickable `WikiTerm.tsx` popovers (`frontend/src/constants/wikiTerms.ts`), and `WikiGlossarySettings.tsx` editor in **Settings**; tested in `tests/backend/test_wiki.py`
- **Windows Developer Tooling & Docs:** Added `restart.ps1` (process-tree + orphan `multiprocessing.spawn` worker cleanup, URL summary), root `README.md` with PowerShell `Set-ExecutionPolicy` note and restart script docs
- **Voice Query Input (Browser Web Speech API):** Added reusable `frontend/src/components/VoiceInputButton.tsx` (zero extra dependencies, live interim transcription, mic permission/unsupported-browser handling) wired into `SemanticSearchPage.tsx` and `ExperimentsPage.tsx`
- **Real-Time Minimum Similarity Slider:** Added instant client-side `Min sim` slider (`0.00` = `off` to `0.95`) in both `SemanticSearchPage.tsx` (filters Rankings, 2D/3D graph highlights/rays, and Generate Answer) and `ExperimentsPage.tsx` (filters each comparison column's chunks, Top/Avg scores, and match counts)
- **Multi-Format Document Ingestion (`.md`, `.txt`, `.html`, `.htm`, `.docx`, `.pdf`):** Added `backend/app/services/document_parsers.py` normalizing all supported formats into clean Markdown (preserving headings, lists, code blocks, and tables; stripping HTML boilerplate; using `pymupdf4llm` with page-by-page fallback & scanned-PDF detection for PDFs), wired into `config.py`, `document_service.py`, and `DocumentsPage.tsx`; tested in `tests/backend/test_document_parsers.py`
- **Semantic Chunking (`semantic` strategy):** Added async `semantic_chunk_text()` in `chunking_strategies.py` (embeds sentences via Ollama `/api/embed`, computes adjacent cosine similarity, splits at topic shifts below the 25th percentile while respecting `min_tokens`/`max_tokens`); wired into `POST /api/documents/upload` (with optional `embedding_model`), `ExperimentService`, `DocumentsPage.tsx` (model selector when `semantic` is active), and `ExperimentsPage.tsx`; tested in `tests/backend/test_chunking.py`
- **Unified Pipeline (`Documents → Chunk Sets → Vector Collections → Compare`):**
  - Replaced confusing `Append to model` auto-naming in `ModelsPage.tsx` with explicit **Create new collection** (mandatory name) vs **Add to existing** (compatible collection dropdown)
  - Added multi-chunk-set support per document (`storage/chunk_sets/`, `/api/documents/.../chunk-sets`) with **`+ New Chunk Set`** inline creation on `DocumentsPage.tsx` (zero re-uploading)
  - Updated `ModelsPage.tsx` to select exact **Chunk Sets** instead of raw documents, added **`Exp`** read-only badges and inline **collection renaming** (`PATCH /api/embeddings/collections/{name}/rename` on both NumPy & ChromaDB)
  - Fixed `exp_exp_` double prefix in `experiment_service.py`, removed legacy `exp_*` collections from `storage/`, and simplified `ExperimentsPage.tsx` into a pure **Compare Collections** view (pick any 2–4 collections, inline `View chunks` preview, real-time `Min sim` slider, voice input, and real `chunking_strategy` detection per collection)
  - Added optional `chunk_set_label` on initial document upload (`models/document.py`, `document_service.py`, `api/documents.py`, `DocumentsPage.tsx`) and standardized concise inline identity (`doc-id · strategy · min–maxt · ovl · count chunks`) across `DocumentsPage.tsx` and `ModelsPage.tsx`
- **Per-Collection Vector Store Selection (`numpy` / `chroma` / `qdrant`) & Side-by-Side Comparison:** Tagged every `CollectionMetadata` with `vector_backend`, added `get_store_for_backend()` and `resolve_collection_store()` so `GET /api/embeddings/collections` lists NumPy, ChromaDB, and Qdrant collections simultaneously and all routes automatically hit each collection's own store
- **Qdrant Vector Store Adapter:** Added embedded persistent `QdrantVectorStore` (`backend/app/vector_store/qdrant_store.py`, stored under `storage/qdrant/` with cosine distance, deterministic UUID5 point IDs, cached local client per path, full rename/filter/delete support); wired into `SettingsPage.tsx`, `ModelsPage.tsx`, and `ExperimentsPage.tsx`; tested in `tests/backend/test_qdrant_store.py`
- **Hybrid Search (`Vector | BM25 | Hybrid`):** Added zero-dependency pure-Python Okapi BM25 scorer (`backend/app/services/bm25.py`), extended `POST /api/search` with `search_mode` and `hybrid_alpha`, added **`Vector | BM25 | Hybrid`** switcher + **`α`** weight slider to `SemanticSearchPage.tsx` (persisted across tab switches), updated `README.md`, `DESIGN.md`, and `ArchitectureDiagram.tsx` with the layered retrieval tree diagram; tested in `tests/backend/test_bm25.py`
- **Persistent UI State & Comparisons Rename:** Added lightweight module-level state caching on `SemanticSearchPage.tsx` and `ExperimentsPage.tsx` so queries, sliders, graph highlights, and comparison results persist across tab switches; renamed nav tab and heading to **`Comparisons`**
- **Retrieval History & Top-K Overlap Metrics:** Persisted search runs and optional RAG answers in `storage/search_history.json` using compact chunk/citation refs + `query_point` (`GET/DELETE /api/search/history`, `GET /api/search/history/{id}/replay`, `POST /api/generate` attaches to un-answered entries or creates a new entry when already answered); added a **`History`** tab inside `SemanticSearchPage.tsx` (instant snapshot replay with no Ollama call) and pairwise **Top-K Overlap (Jaccard)** pills (`|A ∩ B| ÷ |A ∪ B|`, 0%–100%, order-independent) above comparison columns in `ExperimentsPage.tsx`
- **Streaming RAG Answers & Generation Metrics (`v2.0.0`):** Added `OllamaService.stream_generate_answer()` and `POST /api/generate/stream` (SSE with live stage progress `context → model → generating`, token stream, `AbortController` Stop button, and `ttft_ms` / `total_duration_ms` / `tokens_per_second` / token counts); persisted metrics in `storage/search_history.json` (`generated_answer.metrics`), restored them on history replay, and added a `position: fixed` **hover metrics popover** on every History card in `SemanticSearchPage.tsx`
- **Version 2.0.0 Release:** Bumped `APP_VERSION` (`backend/app/config.py`), `frontend/package.json`, `docs/DESIGN.md`, and `README.md` to `2.0.0` and added `CHANGELOG.md`

---

## Backlog & Next Ideas
- [ ] **RAG Evals & Golden Query Set (dedicated page)** — build a structured evaluation workspace with:
  - **Golden Datasets / Golden Query Sets:** Create named benchmark sets per document/collection where each entry holds a `query`, expected relevant `document_id`(s) or `chunk_id`(s) (or answer key phrases), and optional reference ground-truth answer.
  - **Multi-Matrix Evaluation Runs:** Run the entire golden query set automatically across combinations of collections, chunking strategies, embedding models, vector store backends (`numpy` / `chroma` / `qdrant`), HNSW `search_ef` values, and retrieval modes (`vector` / `bm25` / `hybrid`).
  - **Retrieval Metrics:** Compute **Hit Rate@K**, **Recall@K**, **Precision@K**, **MRR (Mean Reciprocal Rank)**, and average latency per query/run.
  - **Generation Metrics (optional local LLM-as-a-Judge):** Score **Faithfulness** (grounded in retrieved context), **Answer Relevance**, and **Context Recall/Precision** using your local Ollama LLM, storing timestamped eval runs for regression tracking over time.
- [ ] **Offline speech-to-text (local Whisper)** — optional local backend alternative to browser Web Speech API for 100% offline voice search
- [ ] **Full `parent_text` storage for `parent_child` chunking** — embed small child chunks for sharp retrieval while sending the full parent section to the LLM (true small-to-big RAG)
- [ ] **Optional reranking role** — re-score Top-K candidates (e.g. Top 20 → Top 5) as described in `docs/DESIGN.md`
- [ ] **Frontend automated tests** — component and interaction tests for key flows
