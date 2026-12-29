# RAG Vector Visualiser `v2.0.0`

A local-first **Retrieval-Augmented Generation (RAG) experimentation and vector-space visualiser** built with React, TypeScript, Plotly.js, FastAPI, and Ollama. See [CHANGELOG.md](CHANGELOG.md) for v2.0.0 release notes.

Inspect how Markdown documents are parsed, chunked, embedded into high-dimensional vector spaces, projected into 2D/3D with PCA & UMAP, searched via cosine similarity, grounded into LLM answers, and compared across experiments.

---

## Features

- **Multi-Format Document Ingestion & Multiple Chunk Sets**
  - Upload **`.md`, `.txt`, `.html`, `.htm`, `.docx`, and `.pdf`** files once (normalized to clean Markdown via `document_parsers.py`, preserving headings, lists, code blocks, and tables, with scanned-PDF detection).
  - Create **multiple named Chunk Sets per document** (no re-uploading!) across **7 chunking strategies**: `markdown_recursive` (default), `markdown_aware`, `fixed_size`, `sentence_window`, `contextual_headers`, `parent_child`, and **`semantic`** (Ollama embedding topic-shift splitting).
  - Configurable `Min tokens`, `Max tokens`, `Overlap`, and optional `Chunk set label` on both initial upload and **`+ New Chunk Set`**.
- **Local Ollama Embeddings & Dual Vector Stores**
  - Dynamically discovers locally installed Ollama models and inspects capabilities via `/api/show` (no hardcoded model names), with an **`All | Embedding | LLM`** filter bar.
  - Embed **exact Chunk Sets** into either a **Create new collection** (mandatory name) or **Add to existing** compatible collection — with inline collection renaming, per-document removal, and consistent inline chunk set metadata (`doc-id · strategy · tokens · ovl · chunks`).
  - Pluggable `VectorStore` backends switchable live in **Settings**: **Local NumPy** (`.npy`/`.json` exact full-scan cosine) and embedded **ChromaDB** (`storage/chroma/`, cosine HNSW with tunable `hnsw:search_ef`, `hnsw:construction_ef`, and `hnsw:M`).
- **Interactive 2D & 3D Vector Explorer**
  - Dimensionality reduction via **PCA** and **UMAP** with cached `.joblib` projections for stable coordinates.
  - Colour by **Document**, **High-Dimensional Semantic Cluster** (K-means on L2-normalized original vectors), or **Markdown Section**.
  - Per-document marker shapes (27 distinct 2D shapes, 7 WebGL 3D shapes) so document identity stays visible in every colour mode.
  - Click any point to inspect full chunk text and its Top 5 **Nearest Neighbours** (computed on original high-dimensional embeddings).
- **Semantic Search, Hybrid Retrieval (BM25 + Vector), Voice Input & Grounded RAG**
  - Switch between **`Vector`**, **`BM25`**, and **`Hybrid`** search modes with a live **`α` (Vector ↔ Keyword)** weight slider — layered cleanly on top of any storage backend (`numpy · exact`, `chroma · HNSW`, `qdrant local · exact`).
  - Type or speak queries (**Web Speech API** mic button), rank nearest chunks, and project the query diamond into the existing 2D/3D space.
  - Real-time **`Min sim` slider** instantaneously filters Rankings, graph highlights/rays, and LLM context without re-embedding.
  - Highlights Top 1–3 matches (emerald), Top 4+ matches (amber), and dotted query-to-match rays with bidirectional sync between the graph and Retrieval Inspector.
  - Synthesises grounded answers via your selected local Ollama LLM with **live SSE token streaming** (`/api/generate/stream`), stage progress checklist, elapsed timer, **Stop** button, **`TTFT` / `tok/s` / token stats**, verified `[N]` source citations, and an expandable **Context Used** inspector.
- **Experiments & Side-by-Side Collection Comparisons**
  - Unified flow: **Documents → Chunk Sets → Vector Collections → Compare** (no duplicate re-chunking or hidden `exp_*` collections).
  - Select any 2–4 vector collections (with per-collection **`Vector | BM25 | Hybrid`** checkboxes), preview their chunks inline (**`View chunks`**), and compare retrieval rankings, real-time **`Min sim`** filtering, voice queries, similarity scores, and grounded LLM answers side by side.
  - Shows pairwise **Top-K Overlap (Jaccard)** pills (`|A ∩ B| ÷ |A ∪ B|`, 0%–100%) to measure how many unique chunks two retrieval runs have in common (order-independent).
- **Search History, Snapshot Replay & Metrics Popover**
  - Persisted locally in `storage/search_history.json` (`GET/DELETE /api/search/history`, `GET /api/search/history/{id}/replay`) storing lightweight chunk/citation references + scores + projected `query_point` (no duplicated chunk text) plus **`TTFT`**, total latency, `tok/s`, and token counts.
  - **Search → Generate Answer** produces one combined `RAG` entry; regenerating on an entry that already has an answer saves a new entry. Hover any card to inspect its retrieval & RAG metrics popover; click to replay the saved graph, Rankings, and RAG answer without calling Ollama.
- **Interactive Architecture Explorer, Mini-Wiki & Settings**
  - Interactive **System Overview** pipeline diagram covering Ingestion and Query/RAG flows with `Why / Why Not` design decisions and live component counts.
  - Auto-detected clickable **Mini-Wiki** term popovers backed by `storage/wiki_terms.json` (`/api/wiki`) and editable directly in **Settings**.
  - Inspect local storage directories, switch between **Local NumPy / ChromaDB**, tune HNSW knobs, and adjust Ollama URL, file limits, and chunking defaults live.

---

## Architecture

```text
React + TypeScript + Vite (Plotly.js, TanStack Query, Tailwind CSS)
                         │
                   REST API (/api/*)
                         │
          FastAPI + Pydantic + Uvicorn (Python 3.12+)
            ├── DocumentService  (Multi-format parsers & 7 chunking strategies)
            ├── OllamaService    (/api/tags + /api/show discovery, /api/embed, /api/generate)
            ├── VectorStore      (Abstract interface: LocalNumpyVectorStore / ChromaVectorStore)
            ├── VectorProjector  (Cached PCA / UMAP + high-D K-means clusters)
            ├── ExperimentService (Isolated indexing & side-by-side compare)
            └── Wiki API         (Editable JSON glossary in storage/wiki_terms.json)
```

> **Core Invariant:** Reduced 2D/3D coordinates are used strictly for visualisation. All similarity search, nearest-neighbour lookup, and semantic clustering run exclusively on the original high-dimensional embeddings.

### Retrieval Layering (Search Mode vs. Storage Backend)

```text
Your query
   │
   ├──► [BM25]   Keyword scorer (exact word matching over chunk text)
   │
   └──► [Vector] Your collection's cosine search
                 ├── numpy        → exact full scan
                 ├── chroma       → HNSW graph search
                 └── qdrant local → exact full scan
   │
   ▼
[Hybrid] Blends BOTH: α × vector_score + (1 − α) × bm25_norm
```

> **How query embedding works:**
> - **`Vector` & `Hybrid` modes** automatically embed your question in memory using the **exact same Ollama `embedding_model`** that created the collection (never saved to the DB).
> - **In Comparisons**, when comparing collections built with different models, the query is embedded **once per distinct model** and reused for any items sharing that model — incompatible vector spaces are never mixed.
> - **Pure `BM25` mode** skips Ollama completely and scores exact keywords directly against the stored chunk text.

---

## Quick Start

### Prerequisites

- **Python 3.12+**
- **Node.js 20+** and `npm`
- **[Ollama](https://ollama.com/)** running locally (`http://localhost:11434`) with at least one embedding model and optionally a chat/coder LLM pulled, for example:
  ```bash
  ollama pull embeddinggemma
  ollama pull nomic-embed-text
  ollama pull qwen3.5-9b-coder
  ```

### 1. Backend Setup

```bash
cd backend
python -m venv .venv

# Windows (PowerShell)
.venv\Scripts\Activate.ps1
# If PowerShell blocks script execution, run this first (applies to the current terminal only):
# Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
# .venv\Scripts\Activate.ps1

# macOS / Linux
# source .venv/bin/activate

pip install -r requirements.txt
```

> **Tip (Windows):** Running `backend\.venv\Scripts\python.exe -m ...` directly (as shown below) works without activating the virtual environment.

Run the FastAPI server from the repository root:

```bash
# Windows
backend\.venv\Scripts\python.exe -m uvicorn app.main:app --app-dir backend --reload --port 8000

# macOS / Linux
uvicorn app.main:app --app-dir backend --reload --port 8000
```

### 2. Frontend Setup

```bash
cd frontend
npm install
npm run dev
```

Open **http://localhost:5173** in your browser. Vite proxies `/api/*` requests to `http://127.0.0.1:8000`.

### Quick Restart Script (Windows)

Once both environments are installed, you can restart (or stop) the dev servers with a single command from the repository root. The script cleans up stale `uvicorn` process trees (including orphaned `multiprocessing.spawn` workers) and prints all available local URLs:

```powershell
.\restart.ps1           # Restart both backend and frontend (default)
.\restart.ps1 --all     # Same as above
.\restart.ps1 --be      # Restart backend only (port 8000)
.\restart.ps1 --fe      # Restart frontend only (port 5173)
.\restart.ps1 --stop    # Stop both servers without restarting
```

Sample Markdown files are included under [`samples/`](samples/) (`harry-potter-chapters.md`, `harry-potter-highlights.md`, `rag-architecture.md`, `vector-databases.md`, `local-llm-guide.md`) so you can test multi-document chunking, clustering, and search right away.

---

## Verification & Tests

```bash
# Backend pytest suite (48 tests)
backend\.venv\Scripts\python.exe -m pytest tests\backend -v

# Frontend TypeScript check & production build
npm --prefix frontend run build

# Frontend lint
npm --prefix frontend run lint
```

---

## Project Structure

```text
rag-vector-visualiser/
├── backend/
│   ├── app/
│   │   ├── api/            # FastAPI routers (health, config, documents, embeddings, vectors, search, generation, experiments, wiki)
│   │   ├── models/         # Pydantic request & response schemas
│   │   ├── services/       # Multi-format parsers, 7 chunking strategies, Ollama client, RAG synthesis, experiments
│   │   ├── vector_store/   # VectorStore abstract base, LocalNumpyVectorStore, ChromaVectorStore
│   │   └── visualisation/  # PCA / UMAP projection, caching & high-D K-means clustering
│   └── requirements.txt
├── frontend/
│   ├── src/
│   │   ├── components/     # VectorPlot (2D/3D Plotly), ArchitectureDiagram, WikiTerm, WikiGlossarySettings, VoiceInputButton, DocShapeIcon
│   │   ├── constants/      # Palette, 27-shape marker registry, Mini-Wiki auto-matcher
│   │   ├── layouts/        # AppShell navigation
│   │   ├── pages/          # Overview, Documents, Model Config, Vector Explorer, Semantic Search, Experiments, Settings
│   │   ├── services/       # Typed API client
│   │   ├── types/          # Strict TypeScript API contracts
│   │   └── utils/          # Dynamic Ollama model role partitioning
├── docs/
│   ├── DESIGN.md           # Full technical specification
│   ├── PROGRESS.md         # Milestone, enhancements & backlog log
│   └── index.html          # GitHub Pages project showcase
├── samples/                # Sample Markdown documents for testing
├── tests/backend/          # Automated pytest suite
└── restart.ps1             # One-command Windows dev server restart script
```

---

## GitHub Pages Showcase

A static showcase page with live screenshots (`docs/screenshots/`) is available at [`docs/index.html`](docs/index.html). To publish it on GitHub Pages, open **Settings → Pages** in your GitHub repository, set the source to **Deploy from a branch**, and choose the `/docs` folder.

---

## License

Licensed under the [MIT License](LICENSE).
