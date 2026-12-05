import os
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
