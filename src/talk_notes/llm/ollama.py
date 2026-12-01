import base64
import hashlib
import json
import re
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Sequence
from pathlib import Path

from talk_notes.llm.base import LLMError, common_dir, is_image
from talk_notes.util import log

DEFAULT_URL = "http://localhost:11434"
DEFAULT_MODEL = "qwen2.5vl:7b"
NUM_CTX = 32768
# Local vision models handle a few images per request; above this, images are described one by
# one first and the request is sent as text only.
MAX_INLINE_IMAGES = 4
CACHE_DIR = ".llm-cache"

DESCRIBE_PROMPT = """\
This image is from a recorded tech talk. Transcribe all text on it exactly, keeping its structure
(headings, bullets, code blocks). Then describe any diagram, chart or picture in one or two
sentences. If it shows no slide or screen (only the speaker or audience), answer just: NO SLIDE.
"""


class OllamaLLM:
    """Talks to a local Ollama server; sends text and images inline."""

    def __init__(self, model: str | None = None, url: str = DEFAULT_URL, timeout: float = 3600):
        self.model = model or DEFAULT_MODEL
        self.url = url.rstrip("/")
        self.timeout = timeout
        # A local Ollama must not go through HTTP(S)_PROXY, which urllib applies even to localhost.
        host = urllib.parse.urlsplit(self.url).hostname or ""
        local = host in ("localhost", "::1") or host.startswith("127.")
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}) if local else
                                                   urllib.request.ProxyHandler())
        self.name = f"Ollama ({self.model})"

    def ask(self, prompt: str, files: Sequence[Path] = ()) -> str:
        files = [Path(f).resolve() for f in files]
        root = common_dir(files)
        images = [f for f in files if is_image(f)]
        parts = [prompt]
        for f in files:
            if not is_image(f):
                parts.append(f"\n\n--- File {f.relative_to(root)} ---\n{f.read_text()}")
        if len(images) <= MAX_INLINE_IMAGES:
            if images:
                names = ", ".join(str(f.relative_to(root)) for f in images)
                parts.append(f"\n\nAttached images, in order: {names}")
            return self._chat("".join(parts), images)
        cache = root / CACHE_DIR
        for n, image in enumerate(images, 1):
            log(f"  Describing image {n}/{len(images)} with {self.name}")
            parts.append(f"\n\n--- Image {image.relative_to(root)} (described) ---\n{self._describe(image, cache)}")
        return self._chat("".join(parts), [])

    def _describe(self, image: Path, cache: Path) -> str:
        key = hashlib.sha256(self.model.encode() + DESCRIBE_PROMPT.encode() + image.read_bytes()).hexdigest()
        cached = cache / f"{key}.txt"
        if cached.exists():
            return cached.read_text()
        text = self._chat(DESCRIBE_PROMPT, [image])
        cache.mkdir(parents=True, exist_ok=True)
        cached.write_text(text)
        return text

    def _chat(self, content: str, images: Sequence[Path]) -> str:
        message = {"role": "user", "content": content}
        if images:
            message["images"] = [base64.b64encode(f.read_bytes()).decode() for f in images]
        body = json.dumps({"model": self.model, "messages": [message], "stream": False,
                           "options": {"num_ctx": NUM_CTX}}).encode()
        req = urllib.request.Request(f"{self.url}/api/chat", body, {"Content-Type": "application/json"})
        try:
            with self._opener.open(req, timeout=self.timeout) as resp:
                data = json.loads(resp.read())
        except urllib.error.HTTPError as e:
            raise LLMError(f"Ollama returned HTTP {e.code}: {e.read().decode(errors='replace')[:300]}") from None
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            raise LLMError(f"cannot reach Ollama at {self.url}: {e}") from None
        text = re.sub(r"<think>.*?</think>", "", data.get("message", {}).get("content", ""), flags=re.S).strip()
        if not text:
            raise LLMError(f"Ollama ({self.model}) returned an empty answer")
        return text
