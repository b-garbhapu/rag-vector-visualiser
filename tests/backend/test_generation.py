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

    async def stream_generate_answer(
        self, model: str, prompt: str, system: str | None = None, timeout: float = 120.0
    ):
        if self.fail_connect:
            raise OllamaConnectionError("Ollama offline")
        self.last_llm_model = model
        self.last_prompt = prompt
        yield {"type": "token", "token": "Vector "}
        yield {"type": "token", "token": "stores [1]."}
        yield {
            "type": "done",
            "stats": {
                "eval_count": 3,
                "prompt_eval_count": 12,
                "eval_duration_ms": 150,
                "total_duration_ms": 200,
                "tokens_per_second": 20.0,
            },
        }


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


def test_generate_rag_answer_handles_404_and_503(tmp_path: Path, monkeypatch):
    from app.api import embeddings as embeddings_api

    store = _seed_store(tmp_path)
    monkeypatch.setattr(embeddings_api, "get_store_for_backend", lambda _backend: store)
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


def test_generate_rag_answer_records_history_and_replays(tmp_path: Path, monkeypatch):
    from app.api import embeddings as embeddings_api
    from app.api import search as search_api

    store = _seed_store(tmp_path)
    monkeypatch.setattr(embeddings_api, "get_store_for_backend", lambda _backend: store)
    monkeypatch.setattr(search_api, "_history_path", lambda: tmp_path / "search_history.json")
    fake_ollama = _FakeOllamaRagService()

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
                "top_k": 2,
                "chunk_ids": ["c1", "c2"],
                "record_history": True,
                "search_mode": "hybrid",
                "hybrid_alpha": 0.6,
                "algorithm": "pca",
                "dimensions": 2,
                "query_point": {"x": 0.25, "y": -0.5, "z": None},
                "hits": [
                    {"chunk_id": "c1", "rank": 1, "similarity_score": 0.91},
                    {"chunk_id": "c2", "rank": 2, "similarity_score": 0.72},
                ],
            },
        )
        assert resp.status_code == 200

        hist = client.get("/api/search/history").json()
        assert hist["total"] == 1
        entry = hist["entries"][0]
        assert entry["generated_answer"] is not None
        assert entry["generated_answer"]["llm_model"] == "qwen3.5-9b-coder:latest"
        assert "text" not in entry["generated_answer"]["citations"][0]

        fake_ollama.fail_connect = True
        replay = client.get(f"/api/search/history/{entry['entry_id']}/replay")
        assert replay.status_code == 200
        body = replay.json()
        assert body["search"]["query_point"] == {"x": 0.25, "y": -0.5, "z": None}
        assert body["search"]["search_mode"] == "hybrid"
        assert len(body["search"]["results"]) == 2
        assert body["generated_answer"]["answer"] == resp.json()["answer"]
        assert len(body["generated_answer"]["citations"]) == 2
        assert body["generated_answer"]["context_used"] == resp.json()["context_used"]

        # Generating again with an entry that ALREADY has an answer creates a new entry
        fake_ollama.fail_connect = False
        resp2 = client.post(
            "/api/generate",
            json={
                "collection_name": "rag_col",
                "query": "How does chunking work?",
                "llm_model": "qwen3.5-9b-coder:latest",
                "top_k": 2,
                "chunk_ids": ["c1", "c2"],
                "record_history": True,
                "history_entry_id": entry["entry_id"],
                "search_mode": "hybrid",
                "hybrid_alpha": 0.6,
                "algorithm": "pca",
                "dimensions": 2,
                "query_point": {"x": 0.25, "y": -0.5, "z": None},
                "hits": [
                    {"chunk_id": "c1", "rank": 1, "similarity_score": 0.91},
                    {"chunk_id": "c2", "rank": 2, "similarity_score": 0.72},
                ],
            },
        )
        assert resp2.status_code == 200
        assert client.get("/api/search/history").json()["total"] == 2
    finally:
        app.dependency_overrides.clear()


def test_stream_rag_answer_emits_status_tokens_and_done(tmp_path: Path, monkeypatch):
    import json
    from app.api import embeddings as embeddings_api
    from app.api import search as search_api

    store = _seed_store(tmp_path)
    monkeypatch.setattr(embeddings_api, "get_store_for_backend", lambda _backend: store)
    monkeypatch.setattr(search_api, "_history_path", lambda: tmp_path / "search_history.json")
    fake_ollama = _FakeOllamaRagService()

    app.dependency_overrides[get_vector_store] = lambda: store
    app.dependency_overrides[get_ollama_service] = lambda: fake_ollama
    try:
        client = TestClient(app)
        resp = client.post(
            "/api/generate/stream",
            json={
                "collection_name": "rag_col",
                "query": "How do vector stores work?",
                "llm_model": "qwen3.5-9b-coder:latest",
                "chunk_ids": ["c1"],
                "record_history": True,
                "query_point": {"x": 0.1, "y": 0.2, "z": None},
            },
        )
        assert resp.status_code == 200
        assert "text/event-stream" in resp.headers["content-type"]

        events = [
            json.loads(line[6:])
            for line in resp.text.splitlines()
            if line.startswith("data: ")
        ]
        types = [e["type"] for e in events]
        assert "status" in types
        assert types.count("token") == 2
        assert types[-1] == "done"
        done_ev = events[-1]
        assert done_ev["result"]["answer"] == "Vector stores [1]."
        assert done_ev["result"]["cited_indices"] == [1]
        assert done_ev["stats"]["tokens_per_second"] == 20.0
        assert done_ev["stats"]["ttft_ms"] is not None
        hist = client.get("/api/search/history").json()
        assert hist["total"] == 1
        saved_metrics = hist["entries"][0]["generated_answer"]["metrics"]
        assert saved_metrics is not None
        assert saved_metrics["ttft_ms"] == done_ev["stats"]["ttft_ms"]
        assert saved_metrics["eval_count"] == 3
        assert saved_metrics["tokens_per_second"] == 20.0
        replay = client.get(f"/api/search/history/{hist['entries'][0]['entry_id']}/replay")
        assert replay.status_code == 200
        assert replay.json()["stats"]["tokens_per_second"] == 20.0
    finally:
        app.dependency_overrides.clear()
