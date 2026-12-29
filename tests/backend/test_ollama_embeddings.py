"""
Tests for OllamaService model discovery, batch embeddings, and /api/embeddings/models.
"""

import sys
from pathlib import Path
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parents[2] / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.main import app  # noqa: E402
from app.services.ollama_service import (  # noqa: E402
    OllamaConnectionError,
    OllamaModelError,
    OllamaService,
)

client = TestClient(app)


def test_embeddings_models_endpoint_when_connected() -> None:
    tags_request = httpx.Request("GET", "http://localhost:11434/api/tags")
    tags_response = httpx.Response(
        200,
        json={
            "models": [
                {
                    "name": "nomic-embed-text:latest",
                    "size": 274302450,
                    "digest": "abc123",
                    "details": {"family": "nomic-bert", "parameter_size": "137M"},
                },
                {
                    "name": "qwen3.5:9b",
                    "size": 5000000000,
                    "digest": "def456",
                    "details": {"family": "qwen35", "parameter_size": "9B"},
                },
            ]
        },
        request=tags_request,
    )

    async def fake_post(url: str, json: dict[str, object]) -> httpx.Response:
        model_name = json.get("model")
        req = httpx.Request("POST", url)
        if model_name == "nomic-embed-text:latest":
            return httpx.Response(200, json={"capabilities": ["embedding"]}, request=req)
        return httpx.Response(
            200,
            json={"capabilities": ["completion", "tools"]},
            request=req,
        )

    with patch("app.services.ollama_service.httpx.AsyncClient") as mock_client_cls:
        mock_client = mock_client_cls.return_value.__aenter__.return_value
        mock_client.get = AsyncMock(return_value=tags_response)
        mock_client.post = AsyncMock(side_effect=fake_post)

        res = client.get("/api/embeddings/models")

    assert res.status_code == 200
    data = res.json()
    assert data["connected"] is True
    assert len(data["models"]) == 2
    embed_model = data["models"][0]
    assert embed_model["name"] == "nomic-embed-text:latest"
    assert embed_model["family"] == "nomic-bert"
    assert embed_model["capabilities"] == ["embedding"]
    assert embed_model["supports_embedding"] is True
    assert embed_model["supports_completion"] is False

    llm_model = data["models"][1]
    assert llm_model["name"] == "qwen3.5:9b"
    assert llm_model["capabilities"] == ["completion", "tools"]
    assert llm_model["supports_embedding"] is False
    assert llm_model["supports_completion"] is True


def test_embeddings_models_graceful_when_show_fails() -> None:
    tags_request = httpx.Request("GET", "http://localhost:11434/api/tags")
    tags_response = httpx.Response(
        200,
        json={
            "models": [
                {
                    "name": "custom-model:latest",
                    "size": 1234,
                    "digest": "xyz",
                    "details": {},
                }
            ]
        },
        request=tags_request,
    )

    with patch("app.services.ollama_service.httpx.AsyncClient") as mock_client_cls:
        mock_client = mock_client_cls.return_value.__aenter__.return_value
        mock_client.get = AsyncMock(return_value=tags_response)
        mock_client.post = AsyncMock(side_effect=httpx.ConnectError("show failed"))

        res = client.get("/api/embeddings/models")

    assert res.status_code == 200
    data = res.json()
    assert data["connected"] is True
    assert len(data["models"]) == 1
    assert data["models"][0]["capabilities"] == []
    assert data["models"][0]["supports_embedding"] is False
    assert data["models"][0]["supports_completion"] is False


def test_embeddings_models_endpoint_when_offline() -> None:
    with patch("app.services.ollama_service.httpx.AsyncClient") as mock_client_cls:
        mock_client = mock_client_cls.return_value.__aenter__.return_value
        mock_client.get = AsyncMock(side_effect=httpx.ConnectError("Connection refused"))

        res = client.get("/api/embeddings/models")

    assert res.status_code == 200
    data = res.json()
    assert data["connected"] is False
    assert data["models"] == []
    assert "Connection refused" in data["error"]


@pytest.mark.anyio
async def test_embed_texts_returns_validated_vectors() -> None:
    service = OllamaService(base_url="http://localhost:11434")
    mock_request = httpx.Request("POST", "http://localhost:11434/api/embed")
    mock_response = httpx.Response(
        200,
        json={"embeddings": [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]},
        request=mock_request,
    )

    with patch("app.services.ollama_service.httpx.AsyncClient") as mock_client_cls:
        mock_client = mock_client_cls.return_value.__aenter__.return_value
        mock_client.post = AsyncMock(return_value=mock_response)

        vectors = await service.embed_texts("nomic-embed-text", ["hello", "world"])

    assert len(vectors) == 2
    assert len(vectors[0]) == 3


@pytest.mark.anyio
async def test_embed_texts_rejects_inconsistent_dimensions() -> None:
    service = OllamaService(base_url="http://localhost:11434")
    mock_request = httpx.Request("POST", "http://localhost:11434/api/embed")
    mock_response = httpx.Response(
        200,
        json={"embeddings": [[0.1, 0.2, 0.3], [0.4, 0.5]]},
        request=mock_request,
    )

    with patch("app.services.ollama_service.httpx.AsyncClient") as mock_client_cls:
        mock_client = mock_client_cls.return_value.__aenter__.return_value
        mock_client.post = AsyncMock(return_value=mock_response)

        with pytest.raises(OllamaModelError, match="Inconsistent embedding dimension"):
            await service.embed_texts("nomic-embed-text", ["hello", "world"])


@pytest.mark.anyio
async def test_embed_texts_raises_connection_error_when_unreachable() -> None:
    service = OllamaService(base_url="http://localhost:11434")

    with patch("app.services.ollama_service.httpx.AsyncClient") as mock_client_cls:
        mock_client = mock_client_cls.return_value.__aenter__.return_value
        mock_client.post = AsyncMock(side_effect=httpx.ConnectError("Connection refused"))

        with pytest.raises(OllamaConnectionError):
            await service.embed_texts("nomic-embed-text", ["hello"])
