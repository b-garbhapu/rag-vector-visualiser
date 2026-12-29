# Changelog

All notable changes to **RAG Vector Visualiser** are documented in this file.

## [2.0.0] — 2026-12-29

### Added
- **Streaming RAG Answers (SSE):** New `POST /api/generate/stream` endpoint with live stage checklist (`Context → Model load / prompt → Streaming tokens`), live elapsed timer, blinking token cursor, **Stop** button (`AbortController`), and Ollama throughput metrics (`tokens · tok/s · TTFT · total`).
- **Search History, Snapshot Replay & Metrics Popover:** Compact local persistence in `storage/search_history.json` storing chunk/citation references, similarity scores, projected `query_point`, and RAG timing/token metrics (`ttft_ms`, `total_duration_ms`, `eval_duration_ms`, `prompt_eval_count`, `eval_count`, `tokens_per_second`).
  - `Search → Generate Answer` upgrades the same entry into one clean `RAG` entry; regenerating on an already-answered entry creates a new entry.
  - Clicking any history card replays the exact saved graph, Rankings, and RAG answer without calling Ollama.
  - Hovering any history card displays a floating **Retrieval & RAG Metrics** popover.
- **Hybrid Search (`Vector | BM25 | Hybrid`):** Zero-dependency Okapi BM25 scorer blended with vector cosine scores via a live `α` weight slider across any storage backend.
- **Per-Collection Vector Store Selection & Qdrant Support:** Added embedded persistent `QdrantVectorStore` (`qdrant local · exact`) alongside `LocalNumpyVectorStore` (`numpy · exact`) and `ChromaVectorStore` (`chroma · HNSW` with tunable `search_ef`, `construction_ef`, and `M`).
- **Top-K Overlap (Jaccard) in Comparisons:** Pairwise `|A ∩ B| ÷ |A ∪ B|` overlap pills comparing any 2–4 collections or retrieval modes (`Vector`, `BM25`, `Hybrid`) side by side.
- **Multi-Format Ingestion & Semantic Chunking:** Support for `.md`, `.txt`, `.html`, `.htm`, `.docx`, and `.pdf` normalized to Markdown, plus **7 chunking strategies** including embedding-based `semantic` topic-shift splitting.
- **Named Chunk Sets & Unified Pipeline:** `Documents → Chunk Sets → Vector Collections → Compare` with inline collection renaming, multiple chunk sets per document, and persistent UI state across tab switches.
- **Interactive Architecture Explorer & Editable Mini-Wiki:** Live flow diagram on **System Overview** with `Why / Why Not` design decisions and editable `/api/wiki` glossary terms (including **Jaccard Overlap**).
- **Voice Query Input & Real-Time `Min sim` Slider:** Browser Web Speech API mic input and instant client-side similarity threshold filtering in both **Semantic Search** and **Comparisons**.
- **Windows Developer Tooling:** Added `restart.ps1` (`--all`, `--be`, `--fe`, `--stop`) with process-tree cleanup and URL summary.

### Changed
- Renamed **Experiments** navigation tab and page heading to **Comparisons**.
- Removed legacy hidden `exp_*` collections in favor of comparing real vector collections directly.
- Bumped `APP_VERSION` (`backend/app/config.py`), `frontend/package.json`, and `docs/DESIGN.md` to `2.0.0`.

---

## [1.0.0] — Initial MVP & Phases 1–7

- Markdown ingestion, `fixed_size` / `markdown_aware` / `markdown_recursive` chunking.
- Dynamic Ollama model discovery and local NumPy (`.npy`/`.json`) vector storage.
- Cached 2D/3D PCA & UMAP vector explorer with high-D K-means clustering and nearest neighbours.
- Semantic search with query projection, Top-K highlighting, and grounded RAG answers with `[N]` citations.
- Settings page for live runtime configuration.
