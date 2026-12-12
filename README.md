# RAG Vector Visualiser

A local-first **Retrieval-Augmented Generation (RAG) experimentation and vector-space visualiser** built with React, TypeScript, Plotly.js, FastAPI, and Ollama.

Inspect how Markdown documents are parsed, chunked, embedded into high-dimensional vector spaces, projected into 2D/3D with PCA & UMAP, searched via cosine similarity, grounded into LLM answers, and compared across experiments.

---

## Features

- **Document Ingestion & Chunking**
  - Upload `.md` files with configurable file size, character, and chunk limits.
  - Three chunking strategies: `markdown_recursive` (default), `markdown_aware`, and `fixed_size` with configurable token sizes and overlap.
  - Preserves heading hierarchy, source line ranges, and chunk metadata.
- **Local Ollama Embeddings & Collection Management**
  - Dynamically discovers locally installed Ollama models (no hardcoded model names).
  - Batch embedding generation into isolated collections (append to a shared model collection or create separate collections per run).
  - Enforces strict model & dimension compatibility (`409 Conflict` on mismatch).
  - Expand collections to inspect and remove individual documents (single or multi-select) without wiping the whole collection.
- **Interactive 2D & 3D Vector Explorer**
  - Dimensionality reduction via **PCA** and **UMAP** with cached `.joblib` projections for stable coordinates.
  - Colour by **Document**, **High-Dimensional Semantic Cluster** (K-means on L2-normalized original vectors), or **Markdown Section**.
  - Per-document marker shapes (27 distinct 2D shapes, 7 WebGL 3D shapes) so document identity stays visible in every colour mode.
  - Click any point to inspect full chunk text and its Top 5 **Nearest Neighbours** (computed on original high-dimensional embeddings).
- **Semantic Search & Grounded RAG Generation**
  - Embeds natural language queries, ranks nearest chunks using original high-dimensional cosine similarity, and projects the query diamond into the existing 2D/3D space.
  - Highlights Top 1–3 matches (emerald), Top 4+ matches (amber), and dotted query-to-match rays with bidirectional sync between the graph and Retrieval Inspector.
  - Synthesises grounded answers via your selected local Ollama LLM with verified `[N]` source citations and an expandable **Context Used** inspector.
- **Experiments & Side-by-Side Comparisons**
  - Create reproducible experiments over the same source documents with different chunking strategies, token sizes, overlaps, and embedding models.
  - Compare 2–4 experiments side by side on the same benchmark query, including similarity scores, ranked chunks, and independent per-experiment grounded LLM answers.
- **Runtime Settings**
  - Inspect local storage directories and adjust Ollama URL, file limits, and default chunking parameters live via the **Settings** tab.

---

## Architecture

```text
React + TypeScript + Vite (Plotly.js, TanStack Query, Tailwind CSS)
                         │
                   REST API (/api/*)
                         │
          FastAPI + Pydantic + Uvicorn (Python 3.12+)
            ├── DocumentService  (Markdown parser & 3 chunking strategies)
            ├── OllamaService    (Model discovery, /api/embed, /api/generate)
            ├── VectorStore      (Abstract interface + LocalNumpyVectorStore)
            ├── VectorProjector  (Cached PCA / UMAP + K-means clusters)
            └── ExperimentService (Isolated indexing & side-by-side compare)
```

> **Core Invariant:** Reduced 2D/3D coordinates are used strictly for visualisation. All similarity search, nearest-neighbour lookup, and semantic clustering run exclusively on the original high-dimensional embeddings.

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
# macOS / Linux
# source .venv/bin/activate

pip install -r requirements.txt
```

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

Sample Markdown files are included under [`samples/`](samples/) (`harry-potter-chapters.md`, `harry-potter-highlights.md`, `rag-architecture.md`, `vector-databases.md`, `local-llm-guide.md`) so you can test multi-document chunking, clustering, and search right away.

---

## Verification & Tests

```bash
# Backend pytest suite (34 tests)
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
│   │   ├── api/            # FastAPI routers (health, config, documents, embeddings, vectors, search, generation, experiments)
│   │   ├── models/         # Pydantic request & response schemas
│   │   ├── services/       # Chunking, document ingestion, Ollama client, RAG synthesis, experiments
│   │   ├── vector_store/   # VectorStore abstract base & LocalNumpyVectorStore
│   │   └── visualisation/  # PCA / UMAP projection, caching & high-D K-means clustering
│   └── requirements.txt
├── frontend/
│   ├── src/
│   │   ├── components/     # VectorPlot (2D/3D Plotly), DocShapeIcon
│   │   ├── constants/      # Palette & 27-shape marker registry
│   │   ├── layouts/        # AppShell navigation
│   │   ├── pages/          # Overview, Documents, Model Config, Vector Explorer, Semantic Search, Experiments, Settings
│   │   ├── services/       # Typed API client
│   │   └── types/          # Strict TypeScript API contracts
├── docs/
│   ├── DESIGN.md           # Full technical specification
│   ├── PROGRESS.md         # Milestone & implementation log
│   └── index.html          # GitHub Pages project showcase
├── samples/                # Sample Markdown documents for testing
└── tests/backend/          # Automated pytest suite
```

---

## GitHub Pages Showcase

A static showcase page with live screenshots (`docs/screenshots/`) is available at [`docs/index.html`](docs/index.html). To publish it on GitHub Pages, open **Settings → Pages** in your GitHub repository, set the source to **Deploy from a branch**, and choose the `/docs` folder.

---

## License

Licensed under the [MIT License](LICENSE).
