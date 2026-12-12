"""
Async client for local Ollama model discovery and embedding generation.
"""

import logging
import httpx

from app.config import settings
from app.models.embedding import OllamaModelInfo

logger = logging.getLogger(__name__)


class OllamaConnectionError(RuntimeError):
    """Raised when the local Ollama server cannot be reached."""


class OllamaModelError(RuntimeError):
    """Raised when Ollama returns an error for a requested model or embedding."""


class OllamaService:
    """Communicates with the local Ollama REST API."""

    def __init__(self, base_url: str | None = None, timeout: float = 60.0):
        self.base_url = (base_url or settings.OLLAMA_BASE_URL).rstrip("/")
        self.timeout = timeout

    async def list_models(self) -> list[OllamaModelInfo]:
        """Discover all locally available Ollama models via /api/tags."""
        url = f"{self.base_url}/api/tags"
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                response = await client.get(url)
                response.raise_for_status()
                payload = response.json()
        except httpx.HTTPError as exc:
            logger.warning("Failed to list Ollama models from %s: %s", url, exc)
            raise OllamaConnectionError(f"Could not connect to Ollama at {self.base_url}: {exc}") from exc

        models: list[OllamaModelInfo] = []
        for item in payload.get("models", []):
            if not isinstance(item, dict) or "name" not in item:
                continue
            details = item.get("details") or {}
            models.append(
                OllamaModelInfo(
                    name=item["name"],
                    size_bytes=item.get("size"),
                    digest=item.get("digest"),
                    family=details.get("family"),
                    parameter_size=details.get("parameter_size"),
                )
            )
        return models

    async def embed_texts(self, model: str, texts: list[str]) -> list[list[float]]:
        """Generate embedding vectors for a batch of texts using Ollama /api/embed."""
        if not texts:
            return []
        if not model.strip():
            raise OllamaModelError("Embedding model name cannot be empty.")

        url = f"{self.base_url}/api/embed"
        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                response = await client.post(url, json={"model": model, "input": texts})
        except httpx.HTTPError as exc:
            logger.error("Ollama embed request failed at %s: %s", url, exc)
            raise OllamaConnectionError(f"Could not connect to Ollama at {self.base_url}: {exc}") from exc

        if response.status_code >= 400:
            detail = self._extract_error_detail(response)
            raise OllamaModelError(f"Ollama rejected embed request for '{model}': {detail}")

        payload = response.json()
        embeddings = payload.get("embeddings")
        if not isinstance(embeddings, list) or len(embeddings) != len(texts):
            raise OllamaModelError(
                f"Expected {len(texts)} embeddings from '{model}', got {len(embeddings) if isinstance(embeddings, list) else 'invalid response'}."
            )

        expected_dim = len(embeddings[0]) if embeddings else 0
        if expected_dim == 0:
            raise OllamaModelError(f"Model '{model}' returned empty embedding vectors.")

        for idx, vec in enumerate(embeddings):
            if not isinstance(vec, list) or len(vec) != expected_dim:
                raise OllamaModelError(
                    f"Inconsistent embedding dimension at index {idx}: expected {expected_dim}."
                )

        return embeddings

    async def generate_answer(
        self,
        model: str,
        prompt: str,
        system: str | None = None,
        timeout: float = 120.0,
    ) -> str:
        """Generate a completion from a local Ollama LLM via /api/generate."""
        if not model.strip():
            raise OllamaModelError("LLM model name cannot be empty.")
        if not prompt.strip():
            raise OllamaModelError("Prompt cannot be empty.")

        url = f"{self.base_url}/api/generate"
        body: dict[str, object] = {
            "model": model,
            "prompt": prompt,
            "stream": False,
        }
        if system:
            body["system"] = system

        try:
            async with httpx.AsyncClient(timeout=timeout) as client:
                response = await client.post(url, json=body)
        except httpx.HTTPError as exc:
            logger.error("Ollama generate request failed at %s: %s", url, exc)
            raise OllamaConnectionError(
                f"Could not connect to Ollama at {self.base_url}: {exc}"
            ) from exc

        if response.status_code >= 400:
            detail = self._extract_error_detail(response)
            raise OllamaModelError(
                f"Ollama rejected generate request for '{model}': {detail}"
            )

        payload = response.json()
        answer = payload.get("response")
        if not isinstance(answer, str):
            raise OllamaModelError(
                f"Unexpected generate response format from '{model}'."
            )
        return answer.strip()

    @staticmethod
    def _extract_error_detail(response: httpx.Response) -> str:
        try:
            data = response.json()
            if isinstance(data, dict) and "error" in data:
                return str(data["error"])
        except ValueError:
            pass
        return response.text or f"HTTP {response.status_code}"
