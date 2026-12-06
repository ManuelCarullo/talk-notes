import shutil
import subprocess
from collections.abc import Sequence
from pathlib import Path

from talk_notes.llm.base import LLMError, common_dir


class ClaudeCodeLLM:
    """Runs `claude -p` read-only in the folder holding the files and returns what it prints."""

    def __init__(self, model: str | None = None, executable: str = "claude", timeout: float = 1800):
        self.model = model
        self.executable = executable
        self.timeout = timeout
        self.name = f"Claude Code ({model})" if model else "Claude Code"

    def ask(self, prompt: str, files: Sequence[Path] = ()) -> str:
        exe = shutil.which(self.executable)
        if not exe:
            raise LLMError(f"`{self.executable}` CLI not found; install Claude Code or use --llm ollama")
        files = [Path(f).resolve() for f in files]
        cwd = common_dir(files)
        if files:
            listing = "\n".join(f"- {f.relative_to(cwd).as_posix()}" for f in files)
            prompt += f"\n\nRead each of these files from the current folder, including every image:\n{listing}"
        # The prompt goes in on stdin: as an argument, a long one could exceed the command-line length limit.
        cmd = [exe, "-p", "--allowedTools", "Read"]
        if self.model:
            cmd += ["--model", self.model]
        try:
            result = subprocess.run(cmd, cwd=cwd, input=prompt, capture_output=True, encoding="utf-8", check=False,
                                    timeout=self.timeout)
        except subprocess.TimeoutExpired:
            raise LLMError(f"Claude Code did not answer within {self.timeout:.0f}s") from None
        if result.returncode != 0:
            detail = (result.stderr or result.stdout).strip()[-500:]
            raise LLMError(f"Claude Code exited with {result.returncode}: {detail}")
        answer = result.stdout.strip()
        if not answer:
            raise LLMError("Claude Code returned an empty answer")
        return answer
