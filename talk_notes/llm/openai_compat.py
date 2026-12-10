import base64
import io
import json
import os
import re
import urllib.error
import urllib.request
from collections.abc import Sequence
from pathlib import Path

from PIL import Image

from talk_notes.llm.base import (
    CONTEXT_ERROR,
    ContextLengthError,
    LLMError,
    common_dir,
    is_image,
)
from talk_notes.llm.providers import DEFAULT_URL, Provider, openai_provider
from talk_notes.util import log

__all__ = ["DEFAULT_URL", "MAX_IMAGE_SIDE", "OpenAICompatLLM"]
# Slides are mostly text and stay readable at 1024 px; images are most of a report's input tokens.
MAX_IMAGE_SIDE = 1024


def _data_url(path: Path, max_side: int = MAX_IMAGE_SIDE) -> str:
    """The image as a base64 JPEG data URL, downscaled to `max_side` if larger."""
    try:
        with Image.open(path) as im:
            im = im.convert("RGB")
            im.thumbnail((max_side, max_side))
            buf = io.BytesIO()
            im.save(buf, "JPEG", quality=90)
    except OSError as e:
        raise LLMError(f"cannot read image {path}: {e}") from None
    return "data:image/jpeg;base64," + base64.standard_b64encode(buf.getvalue()).decode()


class OpenAICompatLLM:
    """Calls any OpenAI-compatible Chat Completions API: OpenAI, OpenRouter, Gemini, Mistral, a local
    Ollama or vLLM, and so on. Sends text files and images inline.

    `provider` (see `llm/providers.py`) gives the base URL and the environment variable with the key
    (sent only if set, since local servers need none); without one, the `openai` backend's: `url`, else
    OPENAI_BASE_URL, else OpenAI's, with OPENAI_API_KEY. Every provider names its models differently,
    so there is no default model. Only standard request fields are sent, so each model thinks at its
    provider's default effort.
    """

    def __init__(self, model: str | None = None, url: str | None = None, timeout: float = 1800,
                 provider: Provider | None = None):
        provider = provider or openai_provider(url)
        if not model:
            raise LLMError(f"--llm {provider.name} needs a model: set --llm-model, e.g. gpt-6-luna for OpenAI "
                           "or google/gemini-3.5-flash-lite on OpenRouter")
        self.model = model
        self.url = provider.url
        self.key_env = provider.key_env
        self.timeout = timeout
        # Callers may lower it to fit more slides into a small context window (see report.py).
        self.max_image_side = MAX_IMAGE_SIDE
        self.host = provider.host
        self.name = f"OpenAI-compatible API ({self.model} at {self.host})"

    def ask(self, prompt: str, files: Sequence[Path] = ()) -> str:
        files = [Path(f).resolve() for f in files]
        root = common_dir(files)
        content: list[dict] = []
        for f in files:
            name = f.relative_to(root).as_posix()
            if is_image(f):
                content += [{"type": "text", "text": f"Image {name}:"},
                            {"type": "image_url", "image_url": {"url": _data_url(f, self.max_image_side)}}]
            else:
                content.append({"type": "text", "text": f"--- File {name} ---\n{f.read_text(encoding='utf-8')}"})
        content.append({"type": "text", "text": prompt})
        data = self._post({"model": self.model, "messages": [{"role": "user", "content": content}]})

        _log_usage(self.host, data)
        try:
            choice = data["choices"][0]
        except (KeyError, IndexError, TypeError):
            raise LLMError(f"{self.host} returned no answer: {json.dumps(data)[:300]}") from None
        reason = choice.get("finish_reason")
        if reason == "length":
            # On a local server the output limit is usually what the context window has left.
            raise ContextLengthError(f"{self.model} hit its output limit before finishing its answer")
        if reason == "content_filter":
            raise LLMError(f"{self.model} declined to answer (content filter)")
        text = choice.get("message", {}).get("content") or ""
        if isinstance(text, list):  # some servers return content parts
            text = "".join(p.get("text", "") for p in text if isinstance(p, dict))
        text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
        if not text:
            raise LLMError(f"{self.model} returned an empty answer")
        return text

    def _post(self, body: dict) -> dict:
        headers = {"Content-Type": "application/json"}
        if key := os.environ.get(self.key_env):
            headers["Authorization"] = f"Bearer {key}"
        req = urllib.request.Request(f"{self.url}/chat/completions", json.dumps(body).encode(), headers)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return json.loads(resp.read())
        except urllib.error.HTTPError as e:
            detail = _error_message(e.read().decode(errors="replace"))
            if e.code == 401:
                raise LLMError(f"{self.host} refused the API key; set {self.key_env} ({detail})") from None
            if e.code in (400, 413) and CONTEXT_ERROR.search(detail):
                raise ContextLengthError(f"{self.host} returned HTTP {e.code}: {detail}") from None
            raise LLMError(f"{self.host} returned HTTP {e.code}: {detail}") from None
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            raise LLMError(f"cannot reach {self.url}: {e}") from None
        except json.JSONDecodeError:
            raise LLMError(f"{self.host} did not answer with JSON") from None


def _error_message(body: str) -> str:
    """The `error.message` of an error response (a list of them on some servers), else its start."""
    try:
        data = json.loads(body)
        if isinstance(data, list):
            data = data[0]
        return str(data["error"]["message"])
    except (ValueError, LookupError, TypeError):
        return body[:300]


def _log_usage(host: str, data: dict) -> None:
    """Logs the tokens a request used and, where the server reports it (OpenRouter does), its cost."""
    usage = data.get("usage") if isinstance(data, dict) else None
    if not isinstance(usage, dict):
        return
    line = (f"  {host}: {data.get('model', '?')}, {usage.get('prompt_tokens', 0):,} input and "
            f"{usage.get('completion_tokens', 0):,} output tokens")
    if isinstance(usage.get("cost"), int | float):
        line += f", ${usage['cost']:.2f}"
    log(line)
