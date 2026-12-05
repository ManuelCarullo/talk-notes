from collections.abc import Callable, Sequence
from pathlib import Path

from talk_notes.llm.base import LLMError


class FakeLLM:
    """Scripted answers for tests. Records every call in `calls` as (prompt, files)."""

    name = "fake"

    def __init__(self, answers: Sequence[str | Exception] | Callable[[str, list[Path]], str] = ()):
        self._answers = answers if callable(answers) else list(answers)
        self.calls: list[tuple[str, list[Path]]] = []

    def ask(self, prompt: str, files: Sequence[Path] = ()) -> str:
        files = [Path(f) for f in files]
        self.calls.append((prompt, files))
        if callable(self._answers):
            return self._answers(prompt, files)
        if not self._answers:
            raise LLMError("FakeLLM has no scripted answer left")
        answer = self._answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer
