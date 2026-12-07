"""LLM backends behind one interface: `ask(prompt, files) -> str`.

Callers pass a prompt and absolute paths to text and image files; each adapter decides how to
deliver them (an agent CLI reads them from disk, an HTTP model gets them inline). Every failure
surfaces as `LLMError`.

To add a backend, write an adapter module with a class that has a `name` attribute and an
`ask(prompt, files)` method, then add one entry to `ADAPTERS` below.
"""

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Protocol

from talk_notes.llm.anthropic_api import AnthropicLLM
from talk_notes.llm.base import LLMError
from talk_notes.llm.claude_code import ClaudeCodeLLM
from talk_notes.llm.codex import CodexLLM
from talk_notes.llm.fake import FakeLLM
from talk_notes.llm.ollama import DEFAULT_URL as DEFAULT_OLLAMA_URL
from talk_notes.llm.ollama import OllamaLLM
from talk_notes.llm.openai_compat import OpenAICompatLLM

__all__ = ["ADAPTERS", "DEFAULT_OLLAMA_URL", "LLM", "AnthropicLLM", "ClaudeCodeLLM", "CodexLLM", "FakeLLM", "LLMError", "OllamaLLM", "OpenAICompatLLM", "make_llm"]


class LLM(Protocol):
    name: str

    def ask(self, prompt: str, files: Sequence[Path] = ()) -> str:
        """Answer `prompt`, taking the text and image `files` into account. Raises LLMError."""
        ...


# Backend name (as used by --llm) -> factory taking (model, ollama_url, openai_url).
ADAPTERS: dict[str, Callable[[str | None, str, str | None], LLM]] = {
    "anthropic": lambda model, ollama_url, openai_url: AnthropicLLM(model),
    "claude": lambda model, ollama_url, openai_url: ClaudeCodeLLM(model),
    "codex": lambda model, ollama_url, openai_url: CodexLLM(model),
    "ollama": lambda model, ollama_url, openai_url: OllamaLLM(model, ollama_url),
    "openai": lambda model, ollama_url, openai_url: OpenAICompatLLM(model, openai_url),
}


def make_llm(name: str, model: str | None = None, ollama_url: str = DEFAULT_OLLAMA_URL,
             openai_url: str | None = None) -> LLM:
    """The backend `name`. Raises LLMError for an unknown name or a backend that is missing settings."""
    try:
        factory = ADAPTERS[name]
    except KeyError:
        raise LLMError(f"unknown LLM backend {name!r}; choose one of {', '.join(ADAPTERS)}") from None
    return factory(model, ollama_url, openai_url)
