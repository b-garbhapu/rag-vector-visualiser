import sys
from pathlib import Path
from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parents[2] / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.config import settings  # noqa: E402
from app.main import app  # noqa: E402


def test_get_and_patch_config_updates_and_validates():
    original = {
        "OLLAMA_BASE_URL": settings.OLLAMA_BASE_URL,
        "MAX_FILE_SIZE_MB": settings.MAX_FILE_SIZE_MB,
        "MAX_DOCUMENT_CHARS": settings.MAX_DOCUMENT_CHARS,
        "MAX_CHUNKS_PER_DOCUMENT": settings.MAX_CHUNKS_PER_DOCUMENT,
        "MIN_CHUNK_TOKENS": settings.MIN_CHUNK_TOKENS,
        "MAX_CHUNK_TOKENS": settings.MAX_CHUNK_TOKENS,
        "CHUNK_OVERLAP": settings.CHUNK_OVERLAP,
    }
    try:
        client = TestClient(app)

        initial = client.get("/api/config")
        assert initial.status_code == 200
        body = initial.json()
        assert body["vector_backend"] == "LocalNumpyVectorStore"
        assert "documents" in body["storage_paths"]

        updated = client.patch(
            "/api/config",
            json={
                "ollama_base_url": "http://127.0.0.1:11434/",
                "max_file_size_mb": 4,
                "min_chunk_tokens": 80,
                "max_chunk_tokens": 600,
                "chunk_overlap": 100,
            },
        )
        assert updated.status_code == 200
        up_body = updated.json()
        assert up_body["ollama_base_url"] == "http://127.0.0.1:11434"
        assert up_body["max_file_size_mb"] == 4
        assert up_body["max_chunk_tokens"] == 600

        bad_url = client.patch(
            "/api/config",
            json={"ollama_base_url": "ftp://invalid"},
        )
        assert bad_url.status_code == 400

        bad_tokens = client.patch(
            "/api/config",
            json={"min_chunk_tokens": 700, "max_chunk_tokens": 500},
        )
        assert bad_tokens.status_code == 400
    finally:
        for key, value in original.items():
            setattr(settings, key, value)
