"""Text generation by a language model, behind a provider-independent interface."""

from collections.abc import Callable
from functools import lru_cache
from typing import Protocol

from app.config import Settings, get_settings
from app.llm import ollama
from app.llm.errors import LLMError

__all__ = ["LLM", "PROVIDERS", "LLMError", "get_llm"]


class LLM(Protocol):
    def generate(self, system: str, prompt: str) -> str:
        """The model's reply to `prompt`, following the instructions in `system`."""
        ...


# Adding a provider: a module with a `from_settings(settings) -> LLM` function, plus one line
# here and one value in Settings.llm_provider.
PROVIDERS: dict[str, Callable[[Settings], LLM]] = {
    "ollama": ollama.from_settings,
}


@lru_cache
def get_llm() -> LLM:
    settings = get_settings()
    return PROVIDERS[settings.llm_provider](settings)
