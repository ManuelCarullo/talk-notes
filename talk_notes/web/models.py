"""The models the web app offers: suggestions per provider, their names for people and their prices.

A model choice is `backend` or `backend:model` (see `split_model`). Prices are US$ per million input
and output tokens. OpenRouter's come from its public model list, fetched when the app starts, which
also drops suggestions OpenRouter doesn't have or that can't read images; the others are list prices
written down here, so check them now and then.
"""

import json
import os
import shutil
import urllib.request
from collections.abc import Callable
from urllib.parse import urlsplit

from talk_notes.llm.anthropic_api import PRICES as ANTHROPIC_PRICES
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


def openai_url() -> str:
    return os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1"


def openai_provider() -> str:
    """What the `openai` backend is pointed at: openrouter, openai, gemini or the host."""
    host = urlsplit(openai_url()).hostname or ""
    for name, domain in (("openrouter", "openrouter.ai"), ("openai", "api.openai.com"), ("gemini", "googleapis.com")):
        if host.endswith(domain):
            return name
    return host


def provider_label(backend: str) -> str:
    """A backend's name for people: for `openai`, the API it is pointed at."""
    if backend != "openai":
        return PROVIDERS.get(backend, backend)
    provider = openai_provider()
    return {"openrouter": "OpenRouter", "openai": "OpenAI", "gemini": "Gemini"}.get(provider, provider or "OpenAI-compatible API")


def fetch_openrouter_models(timeout: float = 10) -> dict[str, tuple[Price, bool]] | None:
    """OpenRouter's models as {id: ((input, output) price, reads images)}, or None if unreachable."""
    try:
        with urllib.request.urlopen(f"{openai_url().rstrip('/')}/models", timeout=timeout) as resp:
            data = json.loads(resp.read())["data"]
    except (OSError, ValueError, KeyError) as e:
        log(f"Cannot read OpenRouter's model list, so no OpenRouter suggestions or prices: {e}")
        return None
    models = {}
    for m in data:
        try:
            price = (float(m["pricing"]["prompt"]) * 1e6, float(m["pricing"]["completion"]) * 1e6)
        except (KeyError, TypeError, ValueError):
            continue
        models[m["id"]] = (price, "image" in (m.get("architecture") or {}).get("input_modalities", []))
    return models


class Catalog:
    """Model suggestions and prices for the providers this server has keys for."""

    def __init__(self, openrouter: Callable[[], dict | None] = fetch_openrouter_models):
        self.openrouter = openrouter() if os.environ.get("OPENAI_API_KEY") and openai_provider() == "openrouter" \
            else None

    def suggestions(self) -> list[str]:
        """Suggested choices: Claude Code models with CLAUDE_CODE_OAUTH_TOKEN and the `claude` CLI (a
        subscription, so first), Claude API models with ANTHROPIC_API_KEY, OpenAI's or OpenRouter's
        with OPENAI_API_KEY. OpenRouter suggestions it doesn't list as reading images are left out."""
        choices = []
        if os.environ.get("CLAUDE_CODE_OAUTH_TOKEN") and shutil.which("claude"):
            choices += [f"claude:{m}" for m in SUGGESTED_CLAUDE_CODE]
        if os.environ.get("ANTHROPIC_API_KEY"):
            choices += [f"anthropic:{m}" for m in SUGGESTED_ANTHROPIC]
        if os.environ.get("OPENAI_API_KEY"):
            if openai_provider() == "openai":
                choices += [f"openai:{m}" for m in SUGGESTED_OPENAI]
            elif self.openrouter is not None:
                choices += [f"openai:{m}" for m in SUGGESTED_OPENROUTER if self.openrouter.get(m, (None, False))[1]]
        return choices

    def price(self, choice: str) -> Price | None:
        backend, model = split_model(choice)
        if backend == "anthropic":
            return ANTHROPIC_PRICES.get(model or "claude-sonnet-5-5")
        if backend == "openai" and model:
            if self.openrouter is not None:
                return self.openrouter.get(model, (None, False))[0]
            if openai_provider() == "openai":
                return OPENAI_PRICES.get(model)
        return None

    def label(self, choice: str) -> str:
        """The choice's model and, where known, its price: `gpt-6-luna · $0.10 / $0.50`."""
        backend, model = split_model(choice)
        model = model or "default model"
        if backend == "claude":
            return f"{model} · subscription"
        price = self.price(choice)
        return f"{model} · ${price[0]:.2f} / ${price[1]:.2f}" if price else model

    def groups(self, choices: list[str]) -> list[tuple[str, list[tuple[str, str]]]]:
        """The choices as (provider, [(choice, label)]) in their order, for <optgroup>s."""
        groups: dict[str, list[tuple[str, str]]] = {}
        for choice in choices:
            groups.setdefault(provider_label(split_model(choice)[0]), []).append((choice, self.label(choice)))
        return list(groups.items())

    def describe(self, choice: str | None) -> str | None:
        """`model (provider)`, for the talk page."""
        if not choice:
            return None
        backend, model = split_model(choice)
        return f"{model or 'default model'} ({provider_label(backend)})"
