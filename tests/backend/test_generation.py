import sys
from pathlib import Path
from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parents[2] / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.api.embeddings import get_ollama_service, get_vector_store  # noqa: E402
from app.main import app  # noqa: E402
from app.services.ollama_service import OllamaConnectionError  # noqa: E402
from app.vector_store.base import StoredVectorRecord  # noqa: E402
from app.vector_store.local_store import LocalNumpyVectorStore  # noqa: E402


class _FakeOllamaRagService:
    def __init__(self, answer_text: str = "Vector stores use cosine similarity [1].", fail_connect: bool = False):
        self.answer_text = answer_text
        self.fail_connect = fail_connect
        self.last_llm_model: str | None = None
        self.last_prompt: str | None = None

    async def embed_texts(self, model: str, texts: list[str]) -> list[list[float]]:
        if self.fail_connect:
            raise OllamaConnectionError("Ollama offline")
        return [[1.0, 0.0, 0.0] for _ in texts]

    async def generate_answer(
        self, model: str, prompt: str, system: str | None = None, timeout: float = 120.0
    ) -> str:
        if self.fail_connect:
            raise OllamaConnectionError("Ollama offline")
        self.last_llm_model = model
        self.last_prompt = prompt
        return self.answer_text


def _seed_store(tmp_path: Path) -> LocalNumpyVectorStore:
    store = LocalNumpyVectorStore(vectors_dir=tmp_path / "vectors")
    store.upsert_vectors(
        "rag_col",
        "nomic-embed-text",
        [
            StoredVectorRecord(
                chunk_id="c1",
                document_id="doc-1",
                filename="guide.md",
                chunk_index=0,
                heading="Similarity",
                start_line=1,
                end_line=10,
                embedding_model="nomic-embed-text",
                chunking_strategy="markdown_recursive",
                text="Cosine similarity measures the angle between two embedding vectors.",
                vector=[1.0, 0.0, 0.0],
            ),
            StoredVectorRecord(
                chunk_id="c2",
                document_id="doc-1",
                filename="guide.md",
                chunk_index=1,
                heading="Chunking",
                start_line=11,
                end_line=20,
                embedding_model="nomic-embed-text",
                chunking_strategy="markdown_recursive",
                text="Markdown-aware chunking keeps headings paired with paragraphs.",
                vector=[0.2, 0.9, 0.0],
            ),
        ],
    )
    return store


def test_generate_rag_answer_retrieves_context_and_validates_citations(tmp_path: Path):
    store = _seed_store(tmp_path)
    # Include an out-of-range hallucinated citation [99] to verify strict grounding
    fake_ollama = _FakeOllamaRagService(
        answer_text="Cosine similarity compares angles [1], not [99]."
    )

    app.dependency_overrides[get_vector_store] = lambda: store
    app.dependency_overrides[get_ollama_service] = lambda: fake_ollama
    try:
        client = TestClient(app)
        resp = client.post(
            "/api/generate",
            json={
                "collection_name": "rag_col",
                "query": "How does cosine similarity work?",
                "llm_model": "qwen3.5-9b-coder:latest",
                "top_k": 2,
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["llm_model"] == "qwen3.5-9b-coder:latest"
        assert fake_ollama.last_llm_model == "qwen3.5-9b-coder:latest"
        assert "Cosine similarity compares angles" in body["answer"]
        assert len(body["citations"]) == 2
        assert body["citations"][0]["chunk_id"] == "c1"
        assert body["cited_indices"] == [1]
        assert "[1] Source: guide.md > Similarity" in body["context_used"]
    finally:
        app.dependency_overrides.clear()


def test_generate_rag_answer_with_explicit_chunk_ids(tmp_path: Path):
    store = _seed_store(tmp_path)
    fake_ollama = _FakeOllamaRagService(
        answer_text="Markdown-aware chunking keeps headings with paragraphs [1]."
    )

    app.dependency_overrides[get_vector_store] = lambda: store
    app.dependency_overrides[get_ollama_service] = lambda: fake_ollama
    try:
        client = TestClient(app)
        resp = client.post(
            "/api/generate",
            json={
                "collection_name": "rag_col",
                "query": "How does chunking work?",
                "llm_model": "qwen3.5-9b-coder:latest",
                "chunk_ids": ["c2"],
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert len(body["citations"]) == 1
        assert body["citations"][0]["chunk_id"] == "c2"
        assert body["cited_indices"] == [1]
    finally:
        app.dependency_overrides.clear()


def test_generate_rag_answer_handles_404_and_503(tmp_path: Path):
    store = _seed_store(tmp_path)
    fake_ollama = _FakeOllamaRagService(fail_connect=True)

    app.dependency_overrides[get_vector_store] = lambda: store
    app.dependency_overrides[get_ollama_service] = lambda: fake_ollama
    try:
        client = TestClient(app)
        missing = client.post(
            "/api/generate",
            json={
                "collection_name": "missing_col",
                "query": "test",
                "llm_model": "qwen3.5-9b-coder:latest",
            },
        )
        assert missing.status_code == 404

        offline = client.post(
            "/api/generate",
            json={
                "collection_name": "rag_col",
                "query": "test",
                "llm_model": "qwen3.5-9b-coder:latest",
            },
        )
        assert offline.status_code == 503
    finally:
        app.dependency_overrides.clear()
