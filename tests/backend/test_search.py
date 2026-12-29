import sys
from pathlib import Path
import pytest
from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parents[2] / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.api import search as search_api  # noqa: E402
from app.api.embeddings import get_ollama_service, get_vector_store  # noqa: E402
from app.api.vectors import get_vector_projector  # noqa: E402
from app.main import app  # noqa: E402
from app.services.ollama_service import OllamaConnectionError  # noqa: E402
from app.vector_store.base import StoredVectorRecord  # noqa: E402
from app.vector_store.local_store import LocalNumpyVectorStore  # noqa: E402
from app.visualisation.projector import VectorProjector  # noqa: E402


class _FakeOllamaService:
    def __init__(self, query_vec: list[float] | None = None, fail_connect: bool = False):
        self.query_vec = query_vec or [1.0, 0.0, 0.0, 0.0]
        self.fail_connect = fail_connect
        self.last_model: str | None = None

    async def embed_texts(self, model: str, texts: list[str]) -> list[list[float]]:
        if self.fail_connect:
            raise OllamaConnectionError("Ollama offline")
        self.last_model = model
        return [self.query_vec for _ in texts]


def _seed_store(tmp_path: Path) -> tuple[LocalNumpyVectorStore, VectorProjector]:
    store = LocalNumpyVectorStore(vectors_dir=tmp_path / "vectors")
    projector = VectorProjector(cache_dir=tmp_path / "vectors" / "projections")
    records = [
        StoredVectorRecord(
            chunk_id="c1",
            document_id="doc-1",
            filename="alpha.md",
            chunk_index=0,
            heading="Intro",
            start_line=1,
            end_line=10,
            embedding_model="nomic-embed-text",
            chunking_strategy="markdown_recursive",
            text="Exact match about embeddings and cosine similarity.",
            vector=[1.0, 0.0, 0.0, 0.0],
        ),
        StoredVectorRecord(
            chunk_id="c2",
            document_id="doc-1",
            filename="alpha.md",
            chunk_index=1,
            heading="Details",
            start_line=11,
            end_line=20,
            embedding_model="nomic-embed-text",
            chunking_strategy="markdown_recursive",
            text="Partial match about vector storage.",
            vector=[0.7, 0.7, 0.0, 0.0],
        ),
        StoredVectorRecord(
            chunk_id="c3",
            document_id="doc-2",
            filename="beta.md",
            chunk_index=0,
            heading="Other",
            start_line=1,
            end_line=8,
            embedding_model="nomic-embed-text",
            chunking_strategy="markdown_recursive",
            text="Unrelated topic about cooking.",
            vector=[0.0, 0.0, 1.0, 0.0],
        ),
        StoredVectorRecord(
            chunk_id="c4",
            document_id="doc-2",
            filename="beta.md",
            chunk_index=1,
            heading="Notes",
            start_line=9,
            end_line=16,
            embedding_model="nomic-embed-text",
            chunking_strategy="markdown_recursive",
            text="Another orthogonal note.",
            vector=[0.0, 0.0, 0.0, 1.0],
        ),
    ]
    store.upsert_vectors("demo_col", "nomic-embed-text", records)
    return store, projector


@pytest.fixture(autouse=True)
def _isolate_search_history(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(search_api, "_history_path", lambda: tmp_path / "search_history.json")


def test_semantic_search_ranks_high_dim_similarity_and_projects_query(tmp_path: Path):
    store, projector = _seed_store(tmp_path)
    fake_ollama = _FakeOllamaService(query_vec=[0.98, 0.15, 0.0, 0.0])

    app.dependency_overrides[get_vector_store] = lambda: store
    app.dependency_overrides[get_vector_projector] = lambda: projector
    app.dependency_overrides[get_ollama_service] = lambda: fake_ollama
    try:
        client = TestClient(app)
        resp = client.post(
            "/api/search",
            json={
                "collection_name": "demo_col",
                "query": "How does cosine similarity work?",
                "top_k": 3,
                "algorithm": "pca",
                "dimensions": 3,
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["collection_name"] == "demo_col"
        assert body["embedding_model"] == "nomic-embed-text"
        assert fake_ollama.last_model == "nomic-embed-text"
        assert body["dimensions"] == 3
        assert body["query_point"]["z"] is not None
        assert len(body["results"]) == 3
        assert [r["chunk_id"] for r in body["results"][:2]] == ["c1", "c2"]
        assert body["results"][0]["rank"] == 1
        assert body["results"][0]["similarity_score"] > body["results"][1]["similarity_score"]
    finally:
        app.dependency_overrides.clear()


def test_semantic_search_filters_by_document_and_min_similarity(tmp_path: Path):
    store, projector = _seed_store(tmp_path)
    fake_ollama = _FakeOllamaService(query_vec=[1.0, 0.0, 0.0, 0.0])

    app.dependency_overrides[get_vector_store] = lambda: store
    app.dependency_overrides[get_vector_projector] = lambda: projector
    app.dependency_overrides[get_ollama_service] = lambda: fake_ollama
    try:
        client = TestClient(app)
        resp = client.post(
            "/api/search",
            json={
                "collection_name": "demo_col",
                "query": "embeddings",
                "top_k": 10,
                "document_ids": ["doc-1"],
                "min_similarity": 0.8,
            },
        )
        assert resp.status_code == 200
        results = resp.json()["results"]
        assert len(results) == 1
        assert results[0]["chunk_id"] == "c1"
    finally:
        app.dependency_overrides.clear()


def test_semantic_search_returns_404_and_503_errors(tmp_path: Path, monkeypatch):
    from app.api import embeddings as embeddings_api

    store, projector = _seed_store(tmp_path)
    monkeypatch.setattr(embeddings_api, "get_store_for_backend", lambda _backend: store)
    fake_ollama = _FakeOllamaService(fail_connect=True)

    app.dependency_overrides[get_vector_store] = lambda: store
    app.dependency_overrides[get_vector_projector] = lambda: projector
    app.dependency_overrides[get_ollama_service] = lambda: fake_ollama
    try:
        client = TestClient(app)
        missing = client.post(
            "/api/search",
            json={"collection_name": "does_not_exist", "query": "hello"},
        )
        assert missing.status_code == 404

        offline = client.post(
            "/api/search",
            json={"collection_name": "demo_col", "query": "hello"},
        )
        assert offline.status_code == 503
    finally:
        app.dependency_overrides.clear()


def test_search_history_records_deletes_and_clears(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(search_api, "_history_path", lambda: tmp_path / "search_history.json")
    store, projector = _seed_store(tmp_path)
    fake_ollama = _FakeOllamaService(query_vec=[1.0, 0.0, 0.0, 0.0])

    app.dependency_overrides[get_vector_store] = lambda: store
    app.dependency_overrides[get_vector_projector] = lambda: projector
    app.dependency_overrides[get_ollama_service] = lambda: fake_ollama
    try:
        client = TestClient(app)
        assert client.get("/api/search/history").json() == {"entries": [], "total": 0}

        r1 = client.post(
            "/api/search",
            json={
                "collection_name": "demo_col",
                "query": "first query",
                "top_k": 2,
                "search_mode": "vector",
            },
        )
        assert r1.status_code == 200

        r2 = client.post(
            "/api/search",
            json={
                "collection_name": "demo_col",
                "query": "cosine",
                "top_k": 2,
                "search_mode": "bm25",
            },
        )
        assert r2.status_code == 200

        hist = client.get("/api/search/history")
        assert hist.status_code == 200
        data = hist.json()
        assert data["total"] == 2
        assert data["entries"][0]["query"] == "cosine"
        assert data["entries"][0]["search_mode"] == "bm25"
        assert data["entries"][0]["query_point"] is not None
        assert len(data["entries"][0]["hits"]) == 2
        assert data["entries"][1]["query"] == "first query"

        # Replaying a history entry should hydrate results from stored refs without calling Ollama
        # and without creating a duplicate history entry.
        fake_ollama.fail_connect = True
        replay_id = data["entries"][0]["entry_id"]
        replay = client.get(f"/api/search/history/{replay_id}/replay")
        assert replay.status_code == 200
        replay_body = replay.json()
        assert replay_body["search"]["query"] == "cosine"
        assert replay_body["search"]["search_mode"] == "bm25"
        assert replay_body["search"]["query_point"] == data["entries"][0]["query_point"]
        assert len(replay_body["search"]["results"]) == 2
        assert (
            replay_body["search"]["results"][0]["similarity_score"]
            == data["entries"][0]["hits"][0]["similarity_score"]
        )
        assert replay_body["generated_answer"] is None
        assert client.get("/api/search/history").json()["total"] == 2
        fake_ollama.fail_connect = False

        del_id = data["entries"][0]["entry_id"]
        assert client.delete(f"/api/search/history/{del_id}").status_code == 200
        after_one = client.get("/api/search/history").json()
        assert after_one["total"] == 1
        assert after_one["entries"][0]["query"] == "first query"

        assert client.delete("/api/search/history").status_code == 200
        assert client.get("/api/search/history").json() == {"entries": [], "total": 0}
    finally:
        app.dependency_overrides.clear()
