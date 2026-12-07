import base64
import io
from collections.abc import Sequence
from pathlib import Path

from PIL import Image

from talk_notes.llm.base import LLMError, common_dir, is_image
from talk_notes.util import log

# Sonnet writes reports close to Opus's for half the price (one 23-minute talk: $0.30 against
# about $1); --llm-model claude-opus-5-5 picks Opus.
DEFAULT_MODEL = "claude-sonnet-5-5"
# USD per million input and output tokens, for the cost line in the log; other models log tokens only.
PRICES = {"claude-sonnet-5-5": (2.0, 10.0), "claude-opus-5-5": (4.0, 20.0), "claude-haiku-5-5": (0.10, 0.50)}
# Reports can be long, and thinking counts towards the limit; streaming keeps such a request
# within the HTTP timeouts.
MAX_TOKENS = 64000
# The Messages API takes at most 100 images per request, and with more than 20 each must be at
# most 2000 px a side. Images cost about width x height / 750 tokens, so slides dominate a
# report's price; at 1024 px slide text stays readable for about 40% of the tokens of 1568 px
# (the size the API itself scales larger images down to).
MAX_IMAGES = 100
MAX_IMAGE_SIDE = 1024
FALLBACK_BETA = "server-side-fallback-2026-07-01"


def _image_block(path: Path) -> dict:
    """An image content block: the file as JPEG, downscaled to MAX_IMAGE_SIDE if larger."""
    try:
        with Image.open(path) as im:
            im = im.convert("RGB")
            im.thumbnail((MAX_IMAGE_SIDE, MAX_IMAGE_SIDE))
            buf = io.BytesIO()
            im.save(buf, "JPEG", quality=90)
    except OSError as e:
        raise LLMError(f"cannot read image {path}: {e}") from None
    return {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                        "data": base64.standard_b64encode(buf.getvalue()).decode()}}


def _log_usage(message) -> None:
    """One log line with the request's tokens and, for a known model, its cost."""
    usage = message.usage
    line = f"  Claude API usage: {usage.input_tokens} input, {usage.output_tokens} output tokens"
    price = PRICES.get(message.model)
    if price and not usage.cache_read_input_tokens and not usage.cache_creation_input_tokens:
        cost = (usage.input_tokens * price[0] + usage.output_tokens * price[1]) / 1e6
        line += f", about ${cost:.2f}"
    log(line)


class AnthropicLLM:
    """Calls the Claude API (Messages) with an API key; sends text files and images inline.

    Reads the key from ANTHROPIC_API_KEY (or an `ant auth login` profile), like every Anthropic SDK client.
    """

    def __init__(self, model: str | None = None, base_url: str | None = None, timeout: float = 1800):
        self.model = model or DEFAULT_MODEL
        self.base_url = base_url
        self.timeout = timeout
        self.name = f"Claude API ({self.model})"

    def ask(self, prompt: str, files: Sequence[Path] = ()) -> str:
        try:
            import anthropic
        except ImportError:
            raise LLMError("the anthropic package is missing; install talk-notes[anthropic]") from None
        files = [Path(f).resolve() for f in files]
        root = common_dir(files)
        images = [f for f in files if is_image(f)]
        if len(images) > MAX_IMAGES:
            raise LLMError(f"{len(images)} images, but the Claude API takes at most {MAX_IMAGES} per request; "
                           "raise --min-slide-duration or --slide-threshold for fewer slides")
        content: list[dict] = []
        for f in files:
            name = f.relative_to(root).as_posix()
            if is_image(f):
                content += [{"type": "text", "text": f"Image {name}:"}, _image_block(f)]
            else:
                content.append({"type": "text", "text": f"--- File {name} ---\n{f.read_text(encoding='utf-8')}"})
        content.append({"type": "text", "text": prompt})

        try:
            client = anthropic.Anthropic(base_url=self.base_url, timeout=self.timeout)
            # On a refusal, `fallbacks` lets the API rerun the request on the model it recommends.
            with client.beta.messages.stream(model=self.model, max_tokens=MAX_TOKENS,
                                             messages=[{"role": "user", "content": content}],
                                             output_config={"effort": "high"},
                                             betas=[FALLBACK_BETA], fallbacks="default") as stream:
                message = stream.get_final_message()
        except anthropic.AuthenticationError:
            raise LLMError("the Claude API refused the API key; set ANTHROPIC_API_KEY") from None
        except anthropic.APIStatusError as e:
            raise LLMError(f"the Claude API returned HTTP {e.status_code}: {e.message}") from None
        except anthropic.AnthropicError as e:
            raise LLMError(f"Claude API request failed: {e}") from None

        _log_usage(message)
        if message.stop_reason == "refusal":
            raise LLMError("the Claude API declined to answer")
        if message.stop_reason == "max_tokens":
            raise LLMError(f"the Claude API hit the {MAX_TOKENS}-token limit before finishing its answer")
        text = "".join(b.text for b in message.content if b.type == "text").strip()
        if not text:
            raise LLMError("the Claude API returned an empty answer")
        return text
