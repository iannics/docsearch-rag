"""Chat completion with a model served by a local Ollama (POST /api/chat)."""

import httpx

from app.config import Settings
from app.llm.errors import LLMError


class OllamaLLM:
    def __init__(
        self,
        base_url: str,
        model: str,
        timeout: float = 300.0,
        context_tokens: int = 8192,
        client: httpx.Client | None = None,
    ) -> None:
        self._model = model
        self._context_tokens = context_tokens
        self._client = client or httpx.Client(base_url=base_url, timeout=timeout)

    def generate(self, system: str, prompt: str) -> str:
        payload = {
            "model": self._model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            # One JSON object with the whole reply instead of a stream of partial ones.
            "stream": False,
            # Reasoning models (qwen3) would otherwise think aloud before answering:
            # slower, and not needed to quote passages that are already in the prompt.
            "think": False,
            "options": {
                "num_ctx": self._context_tokens,
                # Low temperature: stick to the passages rather than vary the wording.
                "temperature": 0.1,
            },
        }
        try:
            response = self._client.post("/api/chat", json=payload)
        except httpx.HTTPError as exc:
            raise LLMError(f"Ollama unreachable: {exc}") from exc
        if response.is_error:
            raise LLMError(f"Ollama error {response.status_code}: {response.text}")

        try:
            content: str = response.json()["message"]["content"]
        except (ValueError, KeyError, TypeError) as exc:
            raise LLMError(f"unexpected Ollama response: {response.text[:200]}") from exc
        return content.strip()


def from_settings(settings: Settings) -> OllamaLLM:
    return OllamaLLM(
        settings.ollama_base_url,
        settings.llm_model,
        timeout=settings.llm_timeout_seconds,
        context_tokens=settings.llm_context_tokens,
    )
