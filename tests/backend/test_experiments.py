import sys
from pathlib import Path
from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parents[2] / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.api.documents import get_document_service  # noqa: E402
from app.api.embeddings import get_ollama_service, get_vector_store  # noqa: E402
from app.api.experiments import get_experiment_service  # noqa: E402
from app.main import app  # noqa: E402
from app.services.document_service import DocumentService  # noqa: E402
from app.services.experiment_service import ExperimentService  # noqa: E402
from app.vector_store.local_store import LocalNumpyVectorStore  # noqa: E402


class _FakeMultiModelOllama:
    """Returns distinct dimensionalities per model to verify isolated experiment spaces."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, int]] = []
        self.generate_calls: list[str] = []

    async def embed_texts(self, model: str, texts: list[str]) -> list[list[float]]:
        self.calls.append((model, len(texts)))
        if "gemma" in model:
            return [[0.9, 0.1, 0.2, 0.0] if "vector" in t.lower() else [0.1, 0.8, 0.1, 0.2] for t in texts]
        return [[0.95, 0.05] if "vector" in t.lower() else [0.1, 0.9] for t in texts]

    async def generate_answer(
        self, model: str, prompt: str, system: str | None = None, timeout: float = 120.0
    ) -> str:
        self.generate_calls.append(model)
        return f"Answer from {model} based on chunk [1]."


def _setup_services(tmp_path: Path):
    doc_service = DocumentService(
        documents_dir=tmp_path / "documents",
        metadata_dir=tmp_path / "metadata",
    )
    vector_store = LocalNumpyVectorStore(vectors_dir=tmp_path / "vectors")
    exp_service = ExperimentService(experiments_dir=tmp_path / "experiments")
    fake_ollama = _FakeMultiModelOllama()

    sample_md = (
        "# Vector Databases\n\n"
        "A vector database indexes high-dimensional embeddings for fast similarity search.\n\n"
        "# Cooking Recipes\n\n"
        "Boil water and add pasta for ten minutes until al dente.\n"
    ).encode("utf-8")

    doc_meta, _ = doc_service.ingest_markdown("notes.md", sample_md, strategy="markdown_recursive")
    return doc_meta, doc_service, vector_store, exp_service, fake_ollama


def test_create_list_compare_and_delete_experiments(tmp_path: Path):
    doc_meta, doc_service, vector_store, exp_service, fake_ollama = _setup_services(tmp_path)

    app.dependency_overrides[get_document_service] = lambda: doc_service
    app.dependency_overrides[get_vector_store] = lambda: vector_store
    app.dependency_overrides[get_experiment_service] = lambda: exp_service
    app.dependency_overrides[get_ollama_service] = lambda: fake_ollama

    try:
        client = TestClient(app)

        exp_a = client.post(
            "/api/experiments",
            json={
                "name": "Exp A - Recursive Nomic",
                "document_ids": [doc_meta.document_id],
                "chunking_strategy": "markdown_recursive",
                "min_tokens": 20,
                "max_tokens": 80,
                "overlap": 10,
                "embedding_model": "nomic-embed-text",
                "projection_algorithm": "pca",
                "top_k": 3,
            },
        )
        assert exp_a.status_code == 201
        data_a = exp_a.json()
        assert data_a["embedding_dimensions"] == 2
        assert data_a["chunk_count"] >= 2

        exp_b = client.post(
            "/api/experiments",
            json={
                "name": "Exp B - Fixed Gemma",
                "document_ids": [doc_meta.document_id],
                "chunking_strategy": "fixed_size",
                "min_tokens": 20,
                "max_tokens": 60,
                "overlap": 5,
                "embedding_model": "embeddinggemma",
                "projection_algorithm": "umap",
                "top_k": 3,
            },
        )
        assert exp_b.status_code == 201
        data_b = exp_b.json()
        assert data_b["embedding_dimensions"] == 4
        assert data_b["collection_name"] != data_a["collection_name"]

        listed = client.get("/api/experiments")
        assert listed.status_code == 200
        assert listed.json()["total"] == 2

        fetched = client.get(f"/api/experiments/{data_a['experiment_id']}")
        assert fetched.status_code == 200
        assert fetched.json()["name"] == "Exp A - Recursive Nomic"

        compared = client.post(
            "/api/experiments/compare",
            json={
                "experiment_ids": [data_a["experiment_id"], data_b["experiment_id"]],
                "query": "How do vector databases search embeddings?",
                "top_k": 2,
                "llm_model": "qwen3.5-9b-coder:latest",
            },
        )
        assert compared.status_code == 200
        cmp_body = compared.json()
        assert len(cmp_body["entries"]) == 2
        assert cmp_body["entries"][0]["top_score"] is not None
        assert len(cmp_body["entries"][0]["results"]) <= 2
        assert len(cmp_body["entries"][1]["results"]) <= 2
        assert cmp_body["entries"][0]["generated_answer"]["cited_indices"] == [1]
        assert cmp_body["entries"][1]["generated_answer"]["cited_indices"] == [1]
        assert len(fake_ollama.generate_calls) == 2

        deleted = client.delete(f"/api/experiments/{data_a['experiment_id']}")
        assert deleted.status_code == 200
        assert deleted.json()["deleted"] is True

        # Remaining list should have 1 experiment and isolated collection for exp_a removed
        listed_after = client.get("/api/experiments")
        assert listed_after.json()["total"] == 1
        assert len(vector_store.list_collections()) == 1
    finally:
        app.dependency_overrides.clear()
