"""LLM backends behind one interface: `ask(prompt, files) -> str`.

Callers pass a prompt and absolute paths to text and image files; each adapter decides how to
deliver them (an agent CLI reads them from disk, an HTTP model gets them inline). Every failure
surfaces as `LLMError`.

To add a backend, write an adapter module with a class that has a `name` attribute and an
`ask(prompt, files)` method, then add one entry to `ADAPTERS` below. Named OpenAI-compatible
providers (TALK_NOTES_OPENAI_PROVIDERS, see `providers.py`) are backends too: see `backends()`.
"""

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Protocol

from talk_notes.llm.anthropic_api import AnthropicLLM
from talk_notes.llm.base import ContextLengthError, LLMError
from talk_notes.llm.claude_code import ClaudeCodeLLM
from talk_notes.llm.codex import CodexLLM
from talk_notes.llm.fake import FakeLLM
from talk_notes.llm.ollama import DEFAULT_URL as DEFAULT_OLLAMA_URL
from talk_notes.llm.ollama import OllamaLLM
from talk_notes.llm.openai_compat import OpenAICompatLLM
from talk_notes.llm.providers import Provider, named_providers

__all__ = ["ADAPTERS", "DEFAULT_OLLAMA_URL", "LLM", "AnthropicLLM", "ClaudeCodeLLM", "CodexLLM", "ContextLengthError", "FakeLLM", "LLMError",
           "OllamaLLM", "OpenAICompatLLM", "Provider", "backends", "is_openai_compatible", "make_llm", "providers"]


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


def providers() -> dict[str, Provider]:
    """The named OpenAI-compatible providers from TALK_NOTES_OPENAI_PROVIDERS. Raises LLMError."""
    return named_providers(set(ADAPTERS))


def backends() -> list[str]:
    """Every backend name `--llm` takes: the built-in ones, then the named providers. Raises LLMError."""
    return sorted(ADAPTERS) + list(providers())


def is_openai_compatible(name: str) -> bool:
    """Whether the backend calls an OpenAI-compatible API, so it needs a model name."""
    return name == "openai" or name not in ADAPTERS


def make_llm(name: str, model: str | None = None, ollama_url: str = DEFAULT_OLLAMA_URL,
             openai_url: str | None = None) -> LLM:
    """The backend `name`. Raises LLMError for an unknown name or a backend that is missing settings."""
    if name in ADAPTERS:
        return ADAPTERS[name](model, ollama_url, openai_url)
    named = providers()
    if name in named:
        return OpenAICompatLLM(model, provider=named[name])
    raise LLMError(f"unknown LLM backend {name!r}; choose one of {', '.join(sorted(ADAPTERS) + list(named))}")
