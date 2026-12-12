import sys
from pathlib import Path
from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parents[2] / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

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


def test_semantic_search_returns_404_and_503_errors(tmp_path: Path):
    store, projector = _seed_store(tmp_path)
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
