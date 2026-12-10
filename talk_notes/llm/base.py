import os
import re
import subprocess
from collections.abc import Sequence
from pathlib import Path

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".gif"}


class LLMError(Exception):
    """An LLM backend could not produce an answer: not installed, unreachable, failed or empty."""


class ContextLengthError(LLMError):
    """The request is larger than the model's context window, or left too little of it for the answer
    (cut off at the output limit), so a smaller request may still work."""


# How servers word a request that doesn't fit: llama.cpp and Lemonade ("exceeds the available context
# size"), OpenAI, OpenRouter and vLLM ("maximum context length", context_length_exceeded).
CONTEXT_ERROR = re.compile(r"context.(size|length|window)|prompt is too long", re.IGNORECASE)


def common_dir(files: Sequence[Path]) -> Path:
    """The deepest folder containing all `files` (the current folder if there are none)."""
    if not files:
        return Path.cwd()
    return Path(os.path.commonpath([str(Path(f).resolve().parent) for f in files]))


def is_image(path: Path) -> bool:
    return path.suffix.lower() in IMAGE_SUFFIXES


def run_cli(cmd: list[str], cwd: Path, prompt: str, timeout: float) -> tuple[int, str, str]:
    """Run an LLM CLI with `prompt` on stdin; return its exit code, stdout and stderr.

    The prompt goes in as UTF-8 bytes, unchanged: text mode would use the locale encoding and turn
    newlines into CRLF on Windows. Output is decoded as UTF-8 with CRLF turned back into LF.
    Raises subprocess.TimeoutExpired.
    """
    result = subprocess.run(cmd, cwd=cwd, input=prompt.encode("utf-8"), capture_output=True, check=False,
                            timeout=timeout)

    def text(data: bytes) -> str:
        return data.decode("utf-8", errors="replace").replace("\r\n", "\n")

    return result.returncode, text(result.stdout), text(result.stderr)
