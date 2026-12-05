import json
from typing import get_args

import httpx
import pytest

from app.config import Settings
from app.llm import PROVIDERS, LLMError
from app.llm.ollama import OllamaLLM


def llm_with(handler) -> OllamaLLM:
    """An Ollama LLM whose HTTP calls go to `handler` instead of the network."""
    client = httpx.Client(base_url="http://ollama.test", transport=httpx.MockTransport(handler))
    return OllamaLLM("http://ollama.test", "qwen3:8b", context_tokens=4096, client=client)


def test_sends_a_non_streaming_chat_request_and_returns_the_reply() -> None:
    requests: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append({"path": request.url.path, "body": json.loads(request.content)})
        return httpx.Response(
            200, json={"message": {"role": "assistant", "content": "  Leonardo [1].\n"}}
        )

    answer = llm_with(handler).generate("Be brief.", "Who painted it?")

    assert answer == "Leonardo [1]."
    [request] = requests
    assert request["path"] == "/api/chat"
    body = request["body"]
    assert body["model"] == "qwen3:8b"
    assert body["messages"] == [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "Who painted it?"},
    ]
    assert body["stream"] is False
    assert body["think"] is False
    assert body["options"]["num_ctx"] == 4096


def test_ollama_error_is_reported() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, json={"error": 'model "qwen3:8b" not found'})

    with pytest.raises(LLMError, match="not found"):
        llm_with(handler).generate("system", "prompt")


def test_unreachable_ollama_is_reported() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused")

    with pytest.raises(LLMError, match="unreachable"):
        llm_with(handler).generate("system", "prompt")


def test_malformed_response_is_reported() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"done": True})

    with pytest.raises(LLMError, match="unexpected"):
        llm_with(handler).generate("system", "prompt")


def test_every_configurable_provider_is_registered() -> None:
    allowed = get_args(Settings.model_fields["llm_provider"].annotation)

    assert set(allowed) == set(PROVIDERS)
