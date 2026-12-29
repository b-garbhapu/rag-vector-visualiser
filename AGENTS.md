
# AGENTS.md


# Project Context

## Mandatory Reading

Before implementing any feature or making architectural changes:

1. Read `docs/DESIGN.md` completely.
2. Understand the project objectives, architecture and technology stack.
3. Identify the relevant design sections before starting implementation.
4. Follow the architectural principles and constraints defined in the design document.

The design document is the primary reference for:
- Product requirements.
- Technology choices.
- Application architecture.
- Frontend and backend responsibilities.
- Document ingestion.
- Chunking strategies.
- Embedding generation.
- Vector storage.
- Vector visualisation.
- Semantic retrieval.
- RAG generation.
- Experiment management.

If an implementation decision conflicts with the design document:

- Do not silently change the architecture.
- Explain the conflict.
- Propose an alternative.
- Obtain approval before making significant architectural changes.

If the design document is incomplete, identify the gap and propose an appropriate solution.


## Project

RAG Vector Visualiser.

Refer to `docs/DESIGN.md` as the primary technical specification.

## Technology constraints

### Frontend

- React
- TypeScript
- Vite
- Tailwind CSS
- shadcn/ui
- Plotly.js
- React Flow
- Zustand
- TanStack Query

### Backend

- Python 3.12+
- FastAPI
- Pydantic
- Uvicorn
- NumPy
- scikit-learn
- UMAP

### AI infrastructure

- Ollama
- Qwen3.5-9B-Coder for LLM inference
- Locally available Ollama embedding models

### Vector database

- ChromaDB and/or Qdrant.
- Implement a common vector store abstraction.

## Development principles

1. Follow the architecture in `docs/DESIGN.md`.
2. Do not introduce Streamlit.
3. Keep frontend and backend responsibilities separate.
4. Use TypeScript strict mode.
5. Use Pydantic for backend request and response validation.
6. Keep API contracts explicit.
7. Avoid unnecessary dependencies.
8. Write modular, testable code.
9. Do not hardcode Ollama model names.
10. Do not mix embeddings from incompatible models.
11. Never use reduced-dimensionality coordinates for actual similarity calculations.
12. Preserve document and chunk metadata throughout the pipeline.
13. Keep vector database implementations interchangeable.
14. Keep the application local-first.
15. Do not introduce external AI APIs unless explicitly requested.

## Implementation instructions

- Implement one development phase at a time.
- Do not implement future phases prematurely.
- Explain architectural decisions when introducing new dependencies.
- Write automated tests for important functionality.
- Update documentation when changing the architecture.
- Keep the application runnable after every development milestone.
- Do not silently change the agreed technology stack.
- Ask for clarification before making major architectural changes.

## UI principles

- Build a polished developer-tool experience.
- Use a consistent design system.
- Prefer reusable React components.
- Support dark theme.
- Avoid generic dashboard aesthetics.
- Prioritise usability of the vector exploration interface.
- Keep graph interactions responsive.
- Ensure graph selections and retrieval results remain synchronised.

## Code quality

- Use meaningful names for variables, functions and components.
- Avoid unnecessary abstraction.
- Keep functions focused and reasonably small.
- Handle exceptions explicitly.
- Avoid swallowing errors.
- Add useful logging.
- Keep secrets and local configuration out of source control.
- Use environment variables for configurable service URLs and settings.

## Testing

- Write unit tests for chunking strategies.
- Write tests for embedding compatibility.
- Test vector similarity calculations.
- Test document metadata preservation.
- Test API validation.
- Test frontend interactions.
- Include integration tests for Ollama and vector storage where practical.
- Always isolate unit/integration tests from real local `storage/` files (e.g., use `tmp_path` and monkeypatch/dependency overrides for vector stores, history files, documents, and wiki/config JSON).
- Clean up any temporary or generated test artifacts after running tests — never leave dummy test data in the app's live `storage/` directory.

## Git practices

- Keep commits focused.
- Do not commit generated vector databases.
- Do not commit uploaded private documents.
- Do not commit local model files.
- Maintain an appropriate `.gitignore`.

## Implementation workflow

Before implementing a feature:

1. Read the relevant sections of `docs/DESIGN.md`.
2. Identify the affected frontend and backend components.
3. Explain the proposed implementation.
4. Implement the smallest complete version.
5. Run relevant tests.
6. Update documentation where necessary.

Do not attempt to implement the entire application in one operation.

The immediate priority is the MVP:

Markdown ingestion → Chunking → Embedding generation → Vector storage → 2D visualisation → Semantic search → Query highlighting.

## Collaboration & Learning Style

- Work **step by step** — complete one small, focused task at a time and check in before moving to the next.
- The user knows programming basics well, is not an expert, and wants to **learn how the system is built** along the way.
- After finishing each task, briefly explain **what was done** and **how it works** (clear and approachable — enough to understand the concepts and wiring without overwhelming detail).
