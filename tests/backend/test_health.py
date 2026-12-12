"""
Tests for /api/health and /api/ollama/status endpoints.
"""

import sys
from pathlib import Path
from unittest.mock import AsyncMock, patch

import httpx
from fastapi.testclient import TestClient

# Ensure backend/ is on sys.path so `app` imports resolve cleanly
BACKEND_DIR = Path(__file__).resolve().parents[2] / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.main import app  # noqa: E402

client = TestClient(app)


def test_health_endpoint_returns_ok() -> None:
    response = client.get("/api/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["app_name"] == "RAG Vector Visualiser"
    assert data["version"] == "0.1.0"


def test_ollama_status_when_reachable() -> None:
    mock_request = httpx.Request("GET", "http://localhost:11434/api/tags")
    mock_response = httpx.Response(
        200,
        json={"models": [{"name": "nomic-embed-text:latest"}, {"name": "qwen3.5-9b-coder:latest"}]},
        request=mock_request,
    )

    with patch("app.api.health.httpx.AsyncClient") as mock_client_cls:
        mock_client = mock_client_cls.return_value.__aenter__.return_value
        mock_client.get = AsyncMock(return_value=mock_response)

        response = client.get("/api/ollama/status")

    assert response.status_code == 200
    data = response.json()
    assert data["connected"] is True
    assert data["model_count"] == 2
    assert "nomic-embed-text:latest" in data["models"]
    assert data["error"] is None


def test_ollama_status_when_unreachable() -> None:
    with patch("app.api.health.httpx.AsyncClient") as mock_client_cls:
        mock_client = mock_client_cls.return_value.__aenter__.return_value
        mock_client.get = AsyncMock(side_effect=httpx.ConnectError("Connection refused"))

        response = client.get("/api/ollama/status")

    assert response.status_code == 200
    data = response.json()
    assert data["connected"] is False
    assert data["model_count"] == 0
    assert data["models"] == []
    assert "Connection refused" in data["error"]
