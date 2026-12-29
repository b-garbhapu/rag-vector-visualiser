"""
Async client for local Ollama model discovery and embedding generation.
"""

import asyncio
from collections.abc import AsyncIterator
import json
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

    async def _fetch_model_capabilities(
        self,
        client: httpx.AsyncClient,
        model_name: str,
    ) -> list[str]:
        """Query Ollama /api/show to discover a model's declared capabilities."""
        url = f"{self.base_url}/api/show"
        try:
            response = await client.post(url, json={"model": model_name})
            response.raise_for_status()
            payload = response.json()
        except (httpx.HTTPError, ValueError) as exc:
            logger.warning(
                "Could not fetch capabilities for Ollama model '%s' from %s: %s",
                model_name,
                url,
                exc,
            )
            return []

        raw_capabilities = payload.get("capabilities")
        if not isinstance(raw_capabilities, list):
            return []
        return [
            str(cap).strip().lower()
            for cap in raw_capabilities
            if isinstance(cap, str) and cap.strip()
        ]

    async def list_models(self) -> list[OllamaModelInfo]:
        """Discover all locally available Ollama models via /api/tags and /api/show."""
        tags_url = f"{self.base_url}/api/tags"
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                response = await client.get(tags_url)
                response.raise_for_status()
                payload = response.json()

                raw_models = [
                    item
                    for item in payload.get("models", [])
                    if isinstance(item, dict) and "name" in item
                ]
                capabilities_list = await asyncio.gather(
                    *(
                        self._fetch_model_capabilities(client, item["name"])
                        for item in raw_models
                    )
                )
        except httpx.HTTPError as exc:
            logger.warning("Failed to list Ollama models from %s: %s", tags_url, exc)
            raise OllamaConnectionError(f"Could not connect to Ollama at {self.base_url}: {exc}") from exc

        models: list[OllamaModelInfo] = []
        for item, capabilities in zip(raw_models, capabilities_list):
            details = item.get("details") or {}
            models.append(
                OllamaModelInfo(
                    name=item["name"],
                    size_bytes=item.get("size"),
                    digest=item.get("digest"),
                    family=details.get("family"),
                    parameter_size=details.get("parameter_size"),
                    capabilities=capabilities,
                    supports_embedding="embedding" in capabilities,
                    supports_completion="completion" in capabilities,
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

    async def stream_generate_answer(
        self,
        model: str,
        prompt: str,
        system: str | None = None,
        timeout: float = 120.0,
    ) -> AsyncIterator[dict[str, object]]:
        """Stream generated tokens from Ollama /api/generate as structured event dicts."""
        url = f"{self.base_url}/api/generate"
        body: dict[str, object] = {
            "model": model,
            "prompt": prompt,
            "stream": True,
        }
        if system:
            body["system"] = system

        try:
            async with httpx.AsyncClient(timeout=timeout) as client:
                async with client.stream("POST", url, json=body) as response:
                    if response.status_code >= 400:
                        raw = await response.aread()
                        detail = raw.decode("utf-8", errors="replace") or f"HTTP {response.status_code}"
                        try:
                            err_json = json.loads(detail)
                            if isinstance(err_json, dict) and "error" in err_json:
                                detail = str(err_json["error"])
                        except ValueError:
                            pass
                        raise OllamaModelError(
                            f"Ollama rejected generate request for '{model}': {detail}"
                        )

                    async for line in response.aiter_lines():
                        if not line.strip():
                            continue
                        try:
                            payload = json.loads(line)
                        except ValueError:
                            continue
                        if isinstance(payload, dict) and payload.get("error"):
                            raise OllamaModelError(
                                f"Ollama stream error for '{model}': {payload['error']}"
                            )
                        chunk = payload.get("response") if isinstance(payload, dict) else None
                        if isinstance(chunk, str) and chunk:
                            yield {"type": "token", "token": chunk}

                        if isinstance(payload, dict) and payload.get("done"):
                            eval_count = payload.get("eval_count")
                            prompt_eval_count = payload.get("prompt_eval_count")
                            eval_duration_ns = payload.get("eval_duration") or 0
                            total_duration_ns = payload.get("total_duration") or 0
                            tok_per_sec = (
                                round(float(eval_count) / (float(eval_duration_ns) / 1e9), 1)
                                if eval_count and eval_duration_ns
                                else None
                            )
                            yield {
                                "type": "done",
                                "stats": {
                                    "eval_count": eval_count,
                                    "prompt_eval_count": prompt_eval_count,
                                    "eval_duration_ms": round(float(eval_duration_ns) / 1e6)
                                    if eval_duration_ns
                                    else None,
                                    "total_duration_ms": round(float(total_duration_ns) / 1e6)
                                    if total_duration_ns
                                    else None,
                                    "tokens_per_second": tok_per_sec,
                                },
                            }
        except httpx.HTTPError as exc:
            logger.error("Ollama streaming generate request failed at %s: %s", url, exc)
            raise OllamaConnectionError(
                f"Could not connect to Ollama at {self.base_url}: {exc}"
            ) from exc

    @staticmethod
    def _extract_error_detail(response: httpx.Response) -> str:
        try:
            data = response.json()
            if isinstance(data, dict) and "error" in data:
                return str(data["error"])
        except ValueError:
            pass
        return response.text or f"HTTP {response.status_code}"
