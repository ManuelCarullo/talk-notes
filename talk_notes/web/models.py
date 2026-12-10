"""The models the web app offers: suggestions per provider, their names for people, prices and whether
they read images.

A model choice is `backend` or `backend:model` (see `split_model`). Prices are US$ per million input
and output tokens. OpenAI-compatible providers (the `openai` backend and the named ones from
TALK_NOTES_OPENAI_PROVIDERS) are offered by what their server is:

- OpenRouter: the suggestions below that its model list has and shows as reading images, with its prices.
- OpenAI: the suggestions below, with list prices written down here (check them now and then).
- Gemini: nothing; name its models in `--models`.
- Any other server (Lemonade, Open WebUI, vLLM, LiteLLM, ...): every chat model its `/models` lists,
  without prices. Whether a model reads images comes from the list where the server says so (OpenRouter's
  `architecture`, Lemonade's `labels`, Open WebUI's `capabilities`); a model said to read only text
  writes reports from the transcript alone and is not offered for the crop.

Model lists are read when the app starts and again in the background when a page is shown, every few
minutes (sooner after a failure), so a server that was asleep shows up once it is back.
"""

import json
import os
import shutil
import threading
import time
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass

from talk_notes.llm import LLMError, Provider, providers
from talk_notes.llm.anthropic_api import PRICES as ANTHROPIC_PRICES
from talk_notes.llm.providers import openai_provider
from talk_notes.util import log
from talk_notes.web.jobs import split_model

Price = tuple[float, float]

# Suggested models; the first suggestion is the default. Claude Code takes its model aliases.
SUGGESTED_CLAUDE_CODE = ["sonnet", "opus", "haiku"]
SUGGESTED_ANTHROPIC = ["claude-sonnet-5-5", "claude-haiku-5-5", "claude-opus-5-5"]
# OpenAI list prices, December 2026.
OPENAI_PRICES: dict[str, Price] = {"gpt-6.1-terra": (1.0, 5.0), "gpt-6-luna": (0.1, 0.5), "gpt-6.2-sol": (2.0, 10.0)}
SUGGESTED_OPENAI = list(OPENAI_PRICES)
SUGGESTED_OPENROUTER = ["anthropic/claude-sonnet-5-5", "google/gemini-4-hydrogen", "google/gemini-3.8-flash",
                        "google/gemini-3.5-flash-lite", "openai/gpt-6.1-terra", "openai/gpt-6-luna",
                        "anthropic/claude-haiku-5-5"]

PROVIDERS = {"anthropic": "Claude API", "claude": "Claude subscription (Claude Code)", "codex": "Codex",
             "ollama": "Ollama"}
KNOWN_HOSTS = {"openrouter": ("openrouter.ai", "OpenRouter"), "openai": ("api.openai.com", "OpenAI"),
               "gemini": ("googleapis.com", "Gemini")}
# Lemonade labels of models that don't chat (image generation, embeddings, speech).
NOT_CHAT_LABELS = {"image", "edit", "embeddings", "embedding", "reranking", "audio", "transcription", "tts", "speech"}
REFRESH_SECONDS, RETRY_SECONDS = 600, 60


@dataclass(frozen=True)
class ModelInfo:
    price: Price | None = None
    vision: bool | None = None  # None: the server doesn't say


def server_kind(provider: Provider) -> str:
    """What a provider's server is: openrouter, openai, gemini or its host."""
    for kind, (domain, _) in KNOWN_HOSTS.items():
        if provider.host == domain or provider.host.endswith("." + domain):
            return kind
    return provider.host


def _model_info(m: dict) -> ModelInfo | None:
    """A `/models` entry as ModelInfo, or None for a model that doesn't chat."""
    vision = None
    if isinstance(arch := m.get("architecture"), dict):  # OpenRouter
        if "text" not in arch.get("output_modalities", ["text"]):
            return None
        vision = "image" in arch.get("input_modalities", [])
    if isinstance(labels := m.get("labels"), list):  # Lemonade
        if NOT_CHAT_LABELS & set(labels) and not {"chat", "vision"} & set(labels):
            return None
        vision = "vision" in labels
    caps = ((m.get("info") or {}).get("meta") or {}).get("capabilities")  # Open WebUI
    if isinstance(caps, dict) and isinstance(caps.get("vision"), bool):
        vision = caps["vision"]
    price = None
    try:
        price = (float(m["pricing"]["prompt"]) * 1e6, float(m["pricing"]["completion"]) * 1e6)
    except (KeyError, TypeError, ValueError):
        pass
    return ModelInfo(price, vision)


def fetch_models(provider: Provider, timeout: float = 10) -> dict[str, ModelInfo] | None:
    """The chat models a provider's `/models` lists, or None if it can't be read."""
    headers = {"Authorization": f"Bearer {provider.key}"} if provider.key else {}
    try:
        with urllib.request.urlopen(urllib.request.Request(f"{provider.url}/models", headers=headers),
                                    timeout=timeout) as resp:
            data = json.loads(resp.read())["data"]
        models = {}
        for m in data:
            if isinstance(m, dict) and isinstance(m.get("id"), str) and (info := _model_info(m)) is not None:
                models[m["id"]] = info
        return models
    except (OSError, ValueError, KeyError, TypeError) as e:
        log(f"Cannot read the model list of {provider.name} ({provider.url}): {e}")
        return None


def configured_providers() -> list[Provider]:
    """The OpenAI-compatible providers set up in the environment: `openai` when OPENAI_API_KEY or
    OPENAI_BASE_URL is set, then the named ones. A malformed TALK_NOTES_OPENAI_PROVIDERS is logged."""
    found = [openai_provider()] if os.environ.get("OPENAI_API_KEY") or os.environ.get("OPENAI_BASE_URL") else []
    try:
        found += list(providers().values())
    except LLMError as e:
        log(str(e))
    return found


class Catalog:
    """Model suggestions, prices and image support for the providers this server has keys or URLs for.

    `fetch(provider)` reads a provider's model list (None when unreachable); `background` refreshes the
    lists in a thread when they are old, else they are read once, here.
    """

    def __init__(self, fetch: Callable[[Provider], dict[str, ModelInfo] | None] = fetch_models,
                 background: bool = True):
        self.fetch = fetch
        self.background = background
        self.providers = {p.name: p for p in configured_providers()}
        self._listed: dict[str, dict[str, ModelInfo]] = {}  # last list read from each provider
        self._due: dict[str, float] = {}
        self._lock = threading.Lock()
        self._refreshing = False
        self._refresh(list(self._fetchable()))

    def _fetchable(self) -> list[Provider]:
        return [p for p in self.providers.values() if server_kind(p) not in ("openai", "gemini")]

    def _refresh(self, due: list[Provider]) -> None:
        for p in due:
            models = self.fetch(p)
            with self._lock:
                if models is not None:
                    self._listed[p.name] = models
                self._due[p.name] = time.monotonic() + (REFRESH_SECONDS if models is not None else RETRY_SECONDS)

    def refresh_if_due(self) -> None:
        """Re-read old model lists in a background thread; the page shows what is known now."""
        if not self.background:
            return
        with self._lock:
            due = [p for p in self._fetchable() if time.monotonic() >= self._due.get(p.name, 0)]
            if not due or self._refreshing:
                return
            self._refreshing = True

        def run():
            try:
                self._refresh(due)
            finally:
                self._refreshing = False

        threading.Thread(target=run, daemon=True, name="talk-notes-models").start()

    def _info(self, backend: str, model: str | None) -> ModelInfo | None:
        provider = self.providers.get(backend)
        if provider is None or not model:
            return None
        if server_kind(provider) == "openai":
            return ModelInfo(OPENAI_PRICES.get(model), True if model in OPENAI_PRICES else None)
        with self._lock:
            return self._listed.get(backend, {}).get(model)

    def suggestions(self) -> list[str]:
        """Suggested choices: Claude Code models with CLAUDE_CODE_OAUTH_TOKEN and the `claude` CLI (a
        subscription, so first), Claude API models with ANTHROPIC_API_KEY, then each OpenAI-compatible
        provider's (see the module docstring)."""
        choices = []
        if os.environ.get("CLAUDE_CODE_OAUTH_TOKEN") and shutil.which("claude"):
            choices += [f"claude:{m}" for m in SUGGESTED_CLAUDE_CODE]
        if os.environ.get("ANTHROPIC_API_KEY"):
            choices += [f"anthropic:{m}" for m in SUGGESTED_ANTHROPIC]
        for name, provider in self.providers.items():
            kind = server_kind(provider)
            if kind == "gemini" or kind in ("openai", "openrouter") and not provider.key:
                continue
            if kind == "openai":
                choices += [f"{name}:{m}" for m in SUGGESTED_OPENAI]
                continue
            with self._lock:
                listed = dict(self._listed.get(name, {}))
            if kind == "openrouter":
                choices += [f"{name}:{m}" for m in SUGGESTED_OPENROUTER if m in listed and listed[m].vision]
            else:
                choices += [f"{name}:{m}" for m in sorted(listed, key=str.lower)]
        return choices

    def price(self, choice: str) -> Price | None:
        backend, model = split_model(choice)
        if backend == "anthropic":
            return ANTHROPIC_PRICES.get(model or "claude-sonnet-5-5")
        info = self._info(backend, model)
        return info.price if info else None

    def vision(self, choice: str) -> bool | None:
        """Whether the choice's model reads images: True, False, or None when nobody says."""
        backend, model = split_model(choice)
        if backend in ("anthropic", "claude", "codex"):
            return True
        info = self._info(backend, model)
        return info.vision if info else None

    def label(self, choice: str) -> str:
        """The choice's model and what is known about it: `gpt-6-luna · $0.10 / $0.50`, `qwen3 · text only`."""
        backend, model = split_model(choice)
        parts = [model or "default model"]
        if backend == "claude":
            parts.append("subscription")
        elif price := self.price(choice):
            parts.append(f"${price[0]:.2f} / ${price[1]:.2f}")
        if self.vision(choice) is False:
            parts.append("text only")
        return " · ".join(parts)

    def provider_label(self, backend: str) -> str:
        """A backend's name for people: for an OpenAI-compatible one, the API it is pointed at."""
        if backend in PROVIDERS:
            return PROVIDERS[backend]
        provider = self.providers.get(backend) or (openai_provider() if backend == "openai" else None)
        if provider is None:
            return backend
        if backend != "openai":
            return provider.name
        kind = server_kind(provider)
        return KNOWN_HOSTS[kind][1] if kind in KNOWN_HOSTS else kind or "OpenAI-compatible API"

    def groups(self, choices: list[str]) -> list[tuple[str, list[tuple[str, str]]]]:
        """The choices as (provider, [(choice, label)]) in their order, for <optgroup>s."""
        groups: dict[str, list[tuple[str, str]]] = {}
        for choice in choices:
            groups.setdefault(self.provider_label(split_model(choice)[0]), []).append((choice, self.label(choice)))
        return list(groups.items())

    def describe(self, choice: str | None) -> str | None:
        """`model (provider)`, for the talk page."""
        if not choice:
            return None
        backend, model = split_model(choice)
        return f"{model or 'default model'} ({self.provider_label(backend)})"
