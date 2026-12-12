"""
Health and Ollama connectivity endpoints.
"""

import logging
import httpx
from fastapi import APIRouter
from pydantic import BaseModel

from app.config import settings

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api", tags=["health"])


class HealthResponse(BaseModel):
    """Response schema for backend health check."""

    status: str
    app_name: str
    version: str


class OllamaStatusResponse(BaseModel):
    """Response schema for local Ollama connectivity check."""

    connected: bool
    base_url: str
    model_count: int
    models: list[str]
    error: str | None = None


@router.get("/health", response_model=HealthResponse)
async def health_check() -> HealthResponse:
    """Return basic application health and version metadata."""
    return HealthResponse(
        status="ok",
        app_name=settings.APP_NAME,
        version=settings.APP_VERSION,
    )


@router.get("/ollama/status", response_model=OllamaStatusResponse)
async def ollama_status() -> OllamaStatusResponse:
    """Check whether the local Ollama server is reachable and list available models."""
    tags_url = f"{settings.OLLAMA_BASE_URL.rstrip('/')}/api/tags"
    try:
        async with httpx.AsyncClient(timeout=3.0) as client:
            response = await client.get(tags_url)
            response.raise_for_status()
            payload = response.json()
    except httpx.HTTPError as exc:
        logger.warning("Ollama status check failed for %s: %s", tags_url, exc)
        return OllamaStatusResponse(
            connected=False,
            base_url=settings.OLLAMA_BASE_URL,
            model_count=0,
            models=[],
            error=str(exc),
        )

    models = [
        item["name"]
        for item in payload.get("models", [])
        if isinstance(item, dict) and "name" in item
    ]
    return OllamaStatusResponse(
        connected=True,
        base_url=settings.OLLAMA_BASE_URL,
        model_count=len(models),
        models=models,
    )
