# RAG Vector Visualiser

## Technical Design Document

**Project name:** `rag-vector-visualiser`  
**Version:** 2.0.0  
**Status:** Active (unified pipeline, hybrid search, streaming RAG & history replay)  
**Architecture:** React frontend + Python backend  
**Deployment:** Local-first  
**Primary AI infrastructure:** Ollama

---

## 1. Project Overview

### 1.1 Purpose

`RAG Vector Visualiser` is a locally hosted application designed to explore, understand, visualise and experiment with Retrieval-Augmented Generation (RAG) systems.

The application allows users to:

- Import Markdown documents
- Process and split documents into manageable chunks
- Generate embeddings using locally available Ollama embedding models
- Store embeddings in a vector database
- Visually explore the embedding space in 2D and 3D
- Submit questions or prompts
- Visualise the query embedding and highlight its nearest document vectors
- Inspect retrieved chunks, their metadata and similarity scores
- Experiment with different chunking strategies and embedding models
- Optionally generate answers using a local LLM and retrieved context

The primary objective is not simply to build another RAG application. It is to build a **RAG experimentation and visual debugging environment**. Users should be able to understand what happens at every stage of the RAG pipeline.

### 1.2 Core Concept

The application has two primary workflows:

#### Workflow A: Document ingestion and visualisation

**Input:** Markdown documents (`.md`)

**Processing:**
- Document validation
- Markdown parsing
- Text extraction
- Chunking
- Embedding generation
- Vector storage
- Dimensionality reduction

**Output:** Interactive 2D/3D vector visualisation. Each vector represents an individual document chunk. Points can be selected to inspect their original content and metadata.

#### Workflow B: Semantic search and retrieval visualisation

**Input:** A natural language question or prompt.

**Processing:**
- Generate query embedding
- Search the vector database
- Retrieve nearest neighbours
- Calculate similarity scores
- Project the query into the existing visualisation

**Output:** Display the query in the graph, highlight the nearest document vectors, show retrieval rankings and similarity scores, allow inspection of individual retrieved chunks, optionally generate an answer using the retrieved context.
## 2. Technology Stack

### 2.1 Frontend

| Technology | Purpose |
|------------|---------|
| React | UI framework |
| TypeScript | Type safety |
| Vite | Frontend build tooling |
| Tailwind CSS | Styling |
| shadcn/ui | UI components |
| Plotly.js | 2D/3D vector visualisation |
| React Flow | RAG pipeline and relationship graphs |
| Zustand | Application state management |
| TanStack Query | API communication and caching |

The frontend must be designed as a **modern, polished developer tool**. Avoid the appearance of a generic administrative dashboard.

**Design inspiration:** Linear, Grafana, Modern developer tools, Data exploration applications.

### 2.2 Backend

| Technology | Purpose |
|------------|---------|
| Python 3.12+ | Backend language |
| FastAPI | REST API |
| Pydantic | Data validation |
| Uvicorn | ASGI server |
| Ollama Python client | Local model integration |
| NumPy | Vector operations |
| UMAP | Dimensionality reduction |
| scikit-learn | PCA and similarity utilities |
| Markdown parser | Document processing |

### 2.3 AI Infrastructure

`Ollama` will provide local model inference.

**Initial model configuration:**

| Role | Model |
|------|-------|
| LLM | `qwen3.5-9b-coder:latest` |
| Embedding model candidates | `nomic-embed-text`, `embeddinggemma` |

The application must **discover available models dynamically through Ollama** (`/api/tags` and `/api/show` capabilities: `embedding`, `completion`, with an `Unclassified` fallback). Do not hardcode model names throughout the application. The user should be able to select the model assigned to each role.

**Supported roles:** Document embedding, Query embedding, Answer generation, Optional reranking.

> **Important:** Document and query embeddings must use compatible embedding models and configurations. Changing the embedding model requires re-embedding the documents into a separate collection.

### 2.4 Vector Database

**Implemented backends:**
- **`LocalNumpyVectorStore`** (default) — `.npy` float32 matrices + companion `.json` metadata under `storage/vectors/` with exact brute-force cosine similarity.
- **`ChromaVectorStore`** — embedded persistent ChromaDB under `storage/chroma/` with cosine HNSW search and tunable `hnsw:search_ef`, `hnsw:construction_ef`, and `hnsw:M` parameters.

**Future candidate:** Qdrant

The vector storage layer is **abstracted behind a common `VectorStore` interface** (`base.py`), switchable live from **Settings** (`VECTOR_STORE_BACKEND`) without modifying ingestion, retrieval, or frontend code.

## 3. Application Architecture

The architecture follows a frontend/backend separation:

```text
                 USER
                   |
                   |
          REACT FRONTEND
          TypeScript / Vite
                   |
          REST API / WebSocket
                   |
                   |
            FASTAPI BACKEND
                   |
       +-----------+-----------+
       |           |           |
   Ingestion   Embeddings   Retrieval
       |           |           |
       |        OLLAMA         |
       |           |           |
       +-----------+-----------+
                   |
              VECTOR STORE
             ChromaDB/Qdrant
                   |
             VISUALISATION
             UMAP / PCA
                   |
             API RESPONSE
                   |
             REACT FRONTEND
                   |
          INTERACTIVE GRAPH
```

### 3.1 Architectural Responsibilities

**React** - Responsible for:
- Application navigation
- Document upload
- Configuration management
- Chunk inspection
- Vector-space visualisation
- Query input
- Retrieval result presentation
- Graph interactions
- Experiment management

**Python backend** - Responsible for:
- Document processing
- Chunk generation
- Embedding generation
- Vector persistence
- Similarity search
- Retrieval orchestration
- Dimensionality reduction
- Experiment metadata
- Answer generation

**Ollama** - Responsible for:
- Local embedding inference
- Local LLM inference
- Model discovery

**Vector database** - Responsible for:
- Vector persistence
- Metadata filtering
- Nearest-neighbour retrieval
- Collection management
Chunk inspection.
Vector-space visualisation.
Query input.
Retrieval result presentation.
Graph interactions.
Experiment management.
Python backend

Responsible for:

Document processing.
Chunk generation.
Embedding generation.
Vector persistence.
Similarity search.
Retrieval orchestration.
Dimensionality reduction.
Experiment metadata.
Answer generation.
Ollama

Responsible for:

Local embedding inference.
Local LLM inference.
Model discovery.
Vector database

Responsible for:

Vector persistence.
Metadata filtering.
Nearest-neighbour retrieval.
Collection management.
### 4. Document Ingestion

#### 4.1 Supported Input

**Supported formats:** Markdown (`.md`), plain text (`.txt`), HTML (`.html`, `.htm`), Word (`.docx`), and PDF (`.pdf`).

All formats are normalized into clean Markdown via `backend/app/services/document_parsers.py` (BeautifulSoup for HTML, `python-docx` preserving headings/lists/tables in order for DOCX, and PyMuPDF / `pymupdf4llm` with page fallback and scanned-PDF detection for PDF) so every format flows through the exact same chunking and retrieval pipeline.

#### 4.2 Initial Document Limits

All limits must be configurable:

| Parameter | Initial default |
|-----------|-----------------|
| Maximum file size | 2 MB |
| Maximum document size | 100,000 characters |
| Maximum chunks per document | 500 |
| Minimum chunk size | 100 tokens |
| Maximum chunk size | 800 tokens |
| Chunk overlap | 120 tokens |
| Encoding | UTF-8 |

These are starting defaults, not permanent restrictions. The application must validate files before processing.

#### 4.3 Markdown Processing

The Markdown parser should preserve:
- Heading hierarchy
- Paragraphs
- Lists
- Code blocks
- Tables
- Source line numbers

Each chunk must retain a reference to its original document and section.

#### 4.4 Chunking Strategies & Named Chunk Sets

Each uploaded document can have **one or more named Chunk Sets** (`storage/chunk_sets/`, plus its initial upload chunk set under `storage/metadata/`) without re-uploading the source file. Every chunk set carries an optional custom label and a consistent inline identity (`doc-id · strategy · min–maxt · ovl · count chunks`).

**Implemented strategies (7):**

1. **`markdown_recursive` (default)** — Markdown structure first, merges undersized sections, recursively splits oversized sections.
2. **`markdown_aware`** — Splits on Markdown headings, paragraphs, lists, and code blocks up to `max_tokens`.
3. **`fixed_size`** — Fixed token-budget sliding window with configurable overlap.
4. **`sentence_window`** — Groups whole sentences up to `max_tokens` with sentence-level overlap (never splits mid-sentence).
5. **`contextual_headers`** — Tracks full Markdown heading hierarchy (`H1 > H2 > H3`) and prepends `[Context: ...]` to each chunk.
6. **`parent_child`** — Hierarchical splitting into larger parent sections and smaller child chunks labeled with their parent heading.
7. **`semantic`** — Async Ollama embedding strategy that computes adjacent-sentence cosine similarity and splits at topic shifts (≤ 25th percentile) while respecting `min_tokens` and `max_tokens`.

## 5. Embedding Generation

### 5.1 Embedding Process

For every document chunk:
1. Extract the chunk content
2. Send it to the selected Ollama embedding model
3. Receive the numerical vector
4. Validate the embedding dimensions
5. Store the vector
6. Associate it with document and chunk metadata

### 5.2 Model Configuration

The user must be able to:
- Discover available Ollama models
- Select an embedding model
- View embedding dimensions
- Select an LLM
- Compare embedding models
- Re-index documents after changing embedding models

Each embedding collection must record:
- Model name
- Model version or digest where available
- Embedding dimensions
- Chunking configuration
- Creation timestamp

> **Important:** Do not mix incompatible embedding spaces.

## 6. Vector Storage and Metadata

Every chunk must have a unique identifier.

**Suggested metadata:**

```json
{
  "document_id": "doc-001",
  "filename": "architecture.md",
  "chunk_id": "chunk-001",
  "heading": "System Architecture",
  "start_line": 20,
  "end_line": 45,
  "chunk_index": 1,
  "embedding_model": "nomic-embed-text",
  "chunking_strategy": "markdown_recursive"
}
```

Store the actual chunk content alongside its metadata.

The application must support:
- Document-level filtering
- Chunk-level retrieval
- Metadata inspection
- Document deletion
- Re-indexing
- Collection management

## ## 7. Vector Visualisation

This is the central feature of the application.

### 7.1 Visualisation Modes

Support:
- 2D vector space
- 3D vector space

The user should be able to switch between the two.

### 7.2 Dimensionality Reduction

Original embeddings may have hundreds or thousands of dimensions. Use dimensionality reduction to generate coordinates for visualisation.

Initial algorithms: UMAP, PCA

The original embedding must remain unchanged.

> **Important architectural rule:** Similarity calculations must use the original high-dimensional embeddings. Do not calculate retrieval similarity using reduced 2D or 3D coordinates.

### 7.3 Vector Representation

Each document chunk is represented by a point.

**Suggested colour categories:**
- Different documents
- Different semantic clusters
- Different document sections
- Different embedding experiments

Support filtering by these attributes.

### 7.4 Point Inspection

Selecting a point should display:
- Document name
- Chunk ID
- Heading
- Source line range
- Chunk text
- Embedding dimensions
- Embedding model
- Nearest neighbouring chunks

The user should be able to navigate from a vector to its original Markdown source.

### 7.5 Projection Stability

The graph should not randomly change position whenever the user submits a new query. Calculate and persist projection coordinates for each experiment. New query embeddings should be transformed into the existing projection space using a compatible projection approach. For UMAP, use a fitted transform where supported. Do not refit the entire projection for every query.

Similarity calculations must use the original high-dimensional embeddings.

Do not calculate retrieval similarity using reduced 2D or 3D coordinates.

7.3 Vector Representation

Each document chunk is represented by a point.

Suggested colour categories:

Different documents.
Different semantic clusters.
Different document sections.
Different embedding experiments.

Support filtering by these attributes.

7.4 Point Inspection

Selecting a point should display:

Document name.
Chunk ID.
Heading.
Source line range.
Chunk text.
Embedding dimensions.
Embedding model.
Nearest neighbouring chunks.

The user should be able to navigate from a vector to its original Markdown source.

7.5 Projection Stability

The graph should not randomly change position whenever the user submits a new query.

Calculate and persist projection coordinates for each experiment.

New query embeddings should be transformed into the existing projection space using a compatible projection approach.

For UMAP, use a fitted transform where supported.

Do not refit the entire projection for every query.

## 8. Query and Retrieval Visualisation

### 8.1 Query Input

Provide a search interface accepting:
- Questions
- Natural language prompts
- Longer text queries
- **Voice input** via the browser's Web Speech API (`VoiceInputButton.tsx`)

### 8.2 Retrieval Configuration

Initial defaults:

| Setting | Default |
|---------|---------|
| Similarity metric | Cosine (exact full scan in NumPy; HNSW in ChromaDB) |
| Top K | 10 |
| Minimum similarity | `0.00` (off) — adjustable via real-time **`Min sim` slider** (client-side live filtering across Rankings, graph highlights/rays, and RAG context) |
| Retrieval type | **`Vector`**, **`BM25`** (keyword), or **`Hybrid`** (`α × vector + (1 − α) × bm25_norm`, default `α = 0.7`) |
| Embedding model | Collection-compatible model |

The user must be able to adjust Top K, search mode (`Vector` / `BM25` / `Hybrid`), `α`, and `Min sim`.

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

### 8.3 Query Processing

When a user submits a query:
1. Generate its embedding
2. Search the vector database
3. Retrieve nearest neighbours
4. Calculate similarity scores
5. Return the original chunk metadata
6. Project the query into the existing visual space
7. Highlight retrieved points

### 8.4 Graph Appearance

**Suggested visual conventions:**

| Element | Appearance |
|---------|------------|
| Normal document chunks | Grey |
| Query point | Large diamond |
| Top 3 matches | Green |
| Matches 4–10 | Yellow |
| Selected point | Blue outline |
| Unrelated points | Muted grey |

The graph must support:
- Zooming
- Panning
- Point selection
- Hover information
- Document filtering
- Search highlighting
- 2D/3D switching

### 8.5 Retrieval Inspector

Provide a dedicated panel displaying:
- Retrieval rank
- Document name
- Chunk ID
- Similarity score
- Chunk preview
- Original section
- Full chunk content

Clicking a retrieval result should select the corresponding vector in the graph. Clicking a vector should select the corresponding retrieval result where applicable. These interactions must remain synchronised.

## 9. RAG Answer Generation

This is an optional but planned feature.

After retrieval, allow the user to request an answer using the selected LLM.

**Initial model:** `qwen3.5-9b-coder:latest`

The generation process:
1. Accept user question
2. Retrieve relevant chunks
3. Construct context from retrieved chunks
4. Send the prompt and context to Ollama
5. Display generated response
6. Display source citations
7. Allow inspection of the context used

The user should be able to compare:
- Retrieved context
- Generated answer
- Source chunks
- Retrieval rankings

The system must not silently invent citations. Every cited source must correspond to a retrieved document chunk.

## 10. User Interface Design

### 10.1 Design Philosophy

The application should feel like a modern developer tool rather than a generic ML dashboard.

**Design inspiration:** Linear, Grafana, Modern IDEs, Data exploration platforms

**Characteristics:**
- Clean typography
- Dark theme as the initial default
- Subtle borders
- Restrained accent colours
- Clear visual hierarchy
- Responsive layout
- Minimal unnecessary decoration

Use a component-based design system.

### 10.2 Main Navigation

Suggested navigation:
- Overview
- Documents
- Vector Explorer
- Semantic Search
- Experiments
- Model Configuration
- Settings

### 10.3 Overview Page

Display:
- Total documents
- Total chunks
- Active embedding model
- Vector collection
- Embedding dimensions
- Last indexing activity
- Ollama connection status

### 10.4 Documents Page

Features:
- Upload Markdown files
- View indexed documents
- View file sizes
- View chunk counts
- Inspect chunking configuration
- Delete documents
- Re-index documents

### 10.5 Vector Explorer Page

Main workspace.

**Suggested layout:**
- Left sidebar: document and collection filters
- Centre: large interactive vector graph
- Right sidebar: selected vector details
- Top toolbar: projection and display settings

### 10.6 Semantic Search Page

**Suggested layout:**
- Search prompt at the top
- Retrieval configuration
- Main vector graph
- Retrieval inspector
- Optional generated answer panel

### 10.7 Model Configuration Page

Display:
- Ollama connection
- Available models
- Active LLM
- Active embedding model
- Embedding dimensions
- Model roles
- Model compatibility warnings
### 10.5 Vector Explorer Page

Main workspace.

**Suggested layout:**
- Left sidebar: document and collection filters
- Centre: large interactive vector graph
- Right sidebar: selected vector details
- Top toolbar: projection and display settings

### 10.6 Semantic Search Page

**Suggested layout:**
- Search prompt at the top
- Retrieval configuration
- Main vector graph
- Retrieval inspector
- Optional generated answer panel

### 10.7 Model Configuration Page

Display:
- Ollama connection
- Available models
- Active LLM
- Active embedding model
- Embedding dimensions
- Model roles
- Model compatibility warnings

## 11. Experiments & Side-by-Side Collection Comparisons

The application follows a single unified workflow rather than maintaining duplicate hidden `exp_*` collections:

```text
Documents (.md/.txt/.html/.docx/.pdf)
  → Named Chunk Sets (7 strategies, multiple per document)
    → Vector Collections (mandatory new name OR add to existing compatible collection)
      → Explore, Search & Compare Side by Side
```

On the **Experiments & Comparisons** page, users select any **2–4 vector collections**, inspect their chunks inline (**`View chunks`**), submit a typed or spoken query, adjust the real-time **`Min sim`** slider, and compare:
- Real `chunking_strategy` (or `mixed (...)`)
- Embedding model & dimensions
- `Top` / `Avg` cosine similarity scores & ranked chunks
- Pairwise **Top-K Overlap (Jaccard)** similarity: `|A ∩ B| ÷ |A ∪ B|` (shared chunk IDs ÷ total unique chunk IDs across both runs, from `0%` = disjoint to `100%` = identical sets; ignores ranking order and scores)
- Optional per-collection grounded LLM answers with verified `[N]` citations and expandable **Context Used**

Never mix vectors from incompatible embedding spaces.

## 12. Project Structure

```text
rag-vector-visualiser/
│
├── frontend/
│   ├── src/
│   │   ├── components/
│   │   ├── pages/
│   │   ├── features/
│   │   │   ├── overview/
│   │   │   ├── documents/
│   │   │   ├── embeddings/
│   │   │   ├── vector-space/
│   │   │   ├── retrieval/
│   │   │   ├── experiments/
│   │   │   └── models/
│   │   ├── hooks/
│   │   ├── services/
│   │   ├── stores/
│   │   ├── types/
│   │   ├── layouts/
│   │   └── App.tsx
│   │
│   ├── package.json
│   └── vite.config.ts
│
├── backend/
│   ├── app/
│   │   ├── api/
│   │   ├── ingestion/
│   │   ├── chunking/
│   │   ├── embeddings/
│   │   ├── vector_store/
│   │   ├── retrieval/
│   │   ├── visualisation/
│   │   ├── experiments/
│   │   ├── models/
│   │   ├── services/
│   │   ├── config.py
│   │   └── main.py
│   │
│   └── requirements.txt
│
├── storage/
│   ├── documents/
│   ├── vectors/
│   ├── metadata/
│   └── experiments/
│
├── tests/
│   ├── backend/
│   └── frontend/
│
├── docs/
│   └── DESIGN.md
│
├── docker-compose.yml
├── .gitignore
└── README.md

## 13. ### 13. API Design

Initial REST API endpoints:

#### Health and configuration
- `GET /api/health`
- `GET /api/ollama/status`
- `GET /api/models`
- `GET /api/config`

#### Documents & Chunk Sets
- `POST   /api/documents/upload` (supports `.md`, `.txt`, `.html`, `.htm`, `.docx`, `.pdf`, optional `chunk_set_label` & `embedding_model` for `semantic`)
- `GET    /api/documents`
- `GET    /api/documents/{document_id}`
- `DELETE /api/documents/{document_id}`
- `GET    /api/documents/{document_id}/chunks`
- `GET    /api/documents/chunk-sets`
- `GET    /api/documents/chunk-sets/{chunk_set_id}`
- `GET    /api/documents/{document_id}/chunk-sets`
- `POST   /api/documents/{document_id}/chunk-sets`
- `DELETE /api/documents/{document_id}/chunk-sets/{chunk_set_id}`

#### Embeddings & Collections
- `GET    /api/embeddings/models` (includes `/api/show` capabilities)
- `POST   /api/embeddings/generate` (accepts `chunk_set_ids` or `document_ids`)
- `GET    /api/embeddings/collections`
- `PATCH  /api/embeddings/collections/{collection_name}/rename`
- `DELETE /api/embeddings/collections/{collection_name}`
- `DELETE /api/embeddings/collections/{collection_name}/documents/{document_id}`

#### Mini-Wiki Glossary
- `GET    /api/wiki`
- `PUT    /api/wiki/{term_key}`
- `DELETE /api/wiki/{term_key}`
- `POST   /api/wiki/reset`

#### Vector visualisation
- `GET  /api/vectors/points`
- `GET  /api/vectors/projection`
- `POST /api/vectors/projection`
- `GET  /api/vectors/{chunk_id}`

#### Retrieval
- `POST /api/search`
- `GET  /api/search/history`
- `GET  /api/search/{query_id}`

#### Experiments
- `POST   /api/experiments`
- `GET    /api/experiments`
- `GET    /api/experiments/{experiment_id}`
- `DELETE /api/experiments/{experiment_id}`
- `POST   /api/experiments/compare`

#### Generation
- `POST /api/generate`

API responses should use consistent Pydantic schemas. Long-running indexing and embedding operations should execute asynchronously and report progress to the frontend. Consider WebSockets or server-sent events for progress reporting.

## 14. Non-functional Requirements

### Performance
- Avoid blocking the UI during document ingestion
- Use batch embedding generation where supported
- Paginate large document collections
- Avoid transferring full embedding arrays unnecessarily
- Cache dimensionality-reduction results
- Use background processing for indexing

### Reliability
- Validate files before ingestion
- Handle Ollama connection failures
- Handle model availability errors
- Detect incompatible embedding dimensions
- Support recovery from interrupted indexing
- Maintain document and collection metadata

### Security and Privacy
- Run locally by default
- Do not send document content to external services
- Do not expose Ollama or backend endpoints unnecessarily
- Validate uploaded file types and sizes
- Restrict file access to configured document directories

### Maintainability
- Separate frontend and backend responsibilities
- Use typed API contracts
- Keep the vector database implementation interchangeable
- Keep model configuration centralised
- Include automated tests

## 15. Development Roadmap

### Phase 1: Foundation
- Set up React + TypeScript + Vite
- Set up FastAPI
- Establish API communication
- Implement application navigation
- Create the initial UI shell
- Connect to Ollama

**Deliverable:** Working application skeleton

### Phase 2: Document ingestion
- Markdown upload
- File validation
- Markdown parsing
- Three chunking strategies
- Chunk inspection
- Metadata persistence

**Deliverable:** Documents can be uploaded and inspected as chunks

### Phase 3: Embeddings and vector storage
- Dynamic Ollama model discovery
- Embedding generation
- Vector database integration
- Collection management
- Embedding metadata

**Deliverable:** Documents are embedded and stored

### Phase 4: Vector visualisation
- UMAP
- PCA
- 2D scatter plot
- 3D scatter plot
- Document filtering
- Point selection
- Chunk inspection

**Deliverable:** Interactive embedding explorer

### Phase 5: Semantic search
- Query input
- Query embedding
- Nearest-neighbour search
- Similarity ranking
- Query point projection
- Nearest-neighbour highlighting
- Retrieval inspector

**Deliverable:** Interactive query and retrieval visualisation

### Phase 6: RAG generation
- Qwen integration
- Context construction
- Answer generation
- Source citations
- Context inspection

**Deliverable:** Complete local RAG workflow

### Phase 7: Experiments and comparisons
- Experiment management
- Chunking comparison
- Embedding model comparison
- Retrieval history
- Retrieval evaluation

**Deliverable:** RAG experimentation environment

## 16. Initial MVP Acceptance Criteria

The first usable release should satisfy the following:

### Document ingestion
- Upload Markdown files
- Validate file sizes
- Parse Markdown
- Support all three chunking strategies
- Display chunk content and metadata

### Embeddings
- Connect to local Ollama
- Discover available models
- Generate embeddings
- Store vectors in the selected database
- Display embedding dimensions

### Visualisation
- Display all document chunks as points
- Support 2D visualisation
- Support 3D visualisation
- Support UMAP and PCA
- Select individual points
- Inspect original chunk content

### Retrieval
- Accept a natural language query
- Generate query embeddings
- Retrieve nearest neighbours
- Display similarity scores
- Highlight matching vectors
- Display the query in the graph
- Synchronise graph selection with retrieval results

### Local operation
- Run without external AI APIs
- Use Ollama for local inference
- Persist documents and vectors locally
- Handle unavailable models gracefully

## 17. Important Architectural Principles

These principles should guide all implementation decisions:

- React owns presentation and interaction
- Python owns document processing and retrieval
- Ollama owns local model inference
- Vector database implementations must be interchangeable
- Original embeddings must never be replaced by dimensionality-reduced coordinates
- Query and document embeddings must be compatible
- Projection coordinates must remain stable within an experiment
- Every vector must retain its original document and chunk reference
- Experiments must be reproducible
- No external AI service should be required for normal operation

## 18. Initial Implementation Priority

Do not attempt to implement every feature at once. The first milestone should be:

**Upload Markdown → Chunk documents → Generate embeddings → Store vectors → Display an interactive 2D graph → Submit a question → Highlight nearest vectors.**

This is the core product. Once this workflow works reliably, expand into 3D, alternative embedding models, RAG answer generation and experiment comparison.

The project should prioritise correctness of retrieval and clarity of visualisation over feature quantity.

---

*End of Design Document*