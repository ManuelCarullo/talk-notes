import os
import subprocess
from collections.abc import Sequence
from pathlib import Path

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".gif"}


class LLMError(Exception):
    """An LLM backend could not produce an answer: not installed, unreachable, failed or empty."""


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
