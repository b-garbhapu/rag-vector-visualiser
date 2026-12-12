# RAG Vector Visualiser

## Technical Design Document

**Project name:** `rag-vector-visualiser`  
**Version:** 0.1.0  
**Status:** Initial design  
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

The application must **discover available models dynamically through Ollama**. Do not hardcode model names throughout the application. The user should be able to select the model assigned to each role.

**Supported roles:** Document embedding, Query embedding, Answer generation, Optional reranking.

> **Important:** Document and query embeddings must use compatible embedding models and configurations. Changing the embedding model requires re-embedding the documents into a separate collection.

### 2.4 Vector Database

**Initial candidates:** ChromaDB, Qdrant

The vector storage layer must be **abstracted behind a common interface**. This should allow changing the underlying vector database without modifying ingestion, retrieval or frontend code.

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

**Initial version:** Markdown (`.md`)

**Future possibilities:** PDF, TXT, HTML, DOCX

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

#### 4.4 Chunking Strategies

Implement three initial strategies:

**Strategy 1: Fixed-size chunking** - Split documents based on token count. Support configurable overlap.

**Strategy 2: Markdown-aware chunking** - Use Markdown structure to identify logical boundaries. Prefer headings, subheadings, paragraphs, lists, code blocks.

**Strategy 3: Recursive chunking** - Attempt to split oversized sections using progressively smaller logical boundaries. Avoid breaking sentences or code blocks unnecessarily.

**Default strategy:** Markdown-aware recursive chunking. The user must be able to switch strategies and compare their impact on retrieval.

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

### 8.2 Retrieval Configuration

Initial defaults:

| Setting | Default |
|---------|---------|
| Similarity metric | Cosine |
| Top K | 10 |
| Minimum similarity | Disabled |
| Retrieval type | Vector search |
| Embedding model | Collection-compatible model |

The user must be able to adjust Top K.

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

## 11. Experiment Management

Experiments are an important part of the application. An experiment should capture:
- Source documents
- Document versions
- Chunking strategy
- Chunk size
- Overlap
- Embedding model
- Embedding model version
- Vector collection
- Projection algorithm
- Retrieval configuration
- Query history
- Retrieval results

Allow users to create multiple experiments using the same source documents.

**Example:**

**Experiment A:**
- Markdown-aware chunking
- 800-token chunks
- 120-token overlap
- nomic-embed-text

**Experiment B:**
- Recursive chunking
- 500-token chunks
- 80-token overlap
- embeddinggemma

Allow comparison of retrieval results between experiments. Never mix vectors from incompatible embedding spaces.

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

#### Documents
- `POST   /api/documents/upload`
- `GET    /api/documents`
- `GET    /api/documents/{document_id}`
- `DELETE /api/documents/{document_id}`
- `POST   /api/documents/{document_id}/index`
- `GET    /api/documents/{document_id}/chunks`

#### Embeddings
- `GET  /api/embeddings/models`
- `POST /api/embeddings/generate`
- `GET  /api/embeddings/collections`
- `POST /api/embeddings/reindex`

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