import base64
import hashlib
import io
import json
import re
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Sequence
from pathlib import Path

from PIL import Image

from talk_notes.llm.base import LLMError, common_dir, is_image
from talk_notes.util import log

DEFAULT_URL = "http://localhost:11434"
DEFAULT_MODEL = "qwen3-vl:8b-instruct"
NUM_CTX = 32768
# Context for describing one image: its tokens, the prompt and MAX_DESCRIPTION_TOKENS. A smaller
# context needs less VRAM, so more of the model runs on the GPU (about 2.5x faster on 8 GB).
DESCRIBE_NUM_CTX = 8192
# Longest answers allowed, in tokens. Small models can get stuck repeating themselves, which
# otherwise goes on until the context is full. Thinking tokens count towards the limit.
MAX_ANSWER_TOKENS = 16000
MAX_DESCRIPTION_TOKENS = 2048
# Images are sent at most this large (long side, pixels): enough for slide text and for finding
# a layout, and much faster than full HD on CPU. Answers about geometry are in fractions anyway.
MAX_IMAGE_SIDE = 1024
# Above this many images per request, images are described one by one first and the request is
# sent as text only. Eight images at MAX_IMAGE_SIDE fit well within NUM_CTX.
MAX_INLINE_IMAGES = 8
CACHE_DIR = ".llm-cache"

DESCRIBE_PROMPT = """\
This image is from a recorded tech talk. Transcribe all text on it exactly, keeping its structure
(headings, bullets, code blocks). Then describe any diagram, chart or picture in one or two
sentences. If it shows no slide or screen (only the speaker or audience), answer just: NO SLIDE.
"""


def _encode(image: Path) -> bytes:
    """The image's bytes, downscaled to MAX_IMAGE_SIDE if it is larger."""
    try:
        with Image.open(image) as im:
            if max(im.size) <= MAX_IMAGE_SIDE:
                return image.read_bytes()
            im = im.convert("RGB")
            im.thumbnail((MAX_IMAGE_SIDE, MAX_IMAGE_SIDE))
            buf = io.BytesIO()
            im.save(buf, "JPEG", quality=90)
            return buf.getvalue()
    except OSError as e:
        raise LLMError(f"cannot read image {image}: {e}") from None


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
                parts.append(f"\n\n--- File {f.relative_to(root).as_posix()} ---\n{f.read_text(encoding='utf-8')}")
        if len(images) <= MAX_INLINE_IMAGES:
            if images:
                names = ", ".join(f.relative_to(root).as_posix() for f in images)
                parts.append(f"\n\nAttached images, in order: {names}")
            return self._chat("".join(parts), images)
        cache = root / CACHE_DIR
        for n, image in enumerate(images, 1):
            log(f"  Describing image {n}/{len(images)} with {self.name}")
            parts.append(f"\n\n--- Image {image.relative_to(root).as_posix()} (described) ---\n{self._describe(image, cache)}")
        return self._chat("".join(parts), [])

    def _describe(self, image: Path, cache: Path) -> str:
        key = hashlib.sha256(self.model.encode() + DESCRIBE_PROMPT.encode() + str(MAX_IMAGE_SIDE).encode()
                             + image.read_bytes()).hexdigest()
        cached = cache / f"{key}.txt"
        if cached.exists():
            return cached.read_text(encoding="utf-8")
        text = self._chat(DESCRIBE_PROMPT, [image], MAX_DESCRIPTION_TOKENS, DESCRIBE_NUM_CTX)
        cache.mkdir(parents=True, exist_ok=True)
        cached.write_text(text, encoding="utf-8")
        return text

    def _chat(self, content: str, images: Sequence[Path], max_tokens: int = MAX_ANSWER_TOKENS,
              num_ctx: int = NUM_CTX) -> str:
        message = {"role": "user", "content": content}
        if images:
            message["images"] = [base64.b64encode(_encode(f)).decode() for f in images]
        body = json.dumps({"model": self.model, "messages": [message], "stream": False,
                           "options": {"num_ctx": num_ctx, "num_predict": max_tokens}}).encode()
        req = urllib.request.Request(f"{self.url}/api/chat", body, {"Content-Type": "application/json"})
        try:
            with self._opener.open(req, timeout=self.timeout) as resp:
                data = json.loads(resp.read())
        except urllib.error.HTTPError as e:
            raise LLMError(f"Ollama returned HTTP {e.code}: {e.read().decode(errors='replace')[:300]}") from None
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            raise LLMError(f"cannot reach Ollama at {self.url}: {e}") from None
        if data.get("done_reason") == "length":
            raise LLMError(f"Ollama ({self.model}) hit the length limit before finishing its answer, "
                           "possibly stuck repeating itself; run again to retry")
        text = re.sub(r"<think>.*?</think>", "", data.get("message", {}).get("content", ""), flags=re.DOTALL).strip()
        if not text:
            raise LLMError(f"Ollama ({self.model}) returned an empty answer")
        return text
