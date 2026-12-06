import shutil
import subprocess
import tempfile
from collections.abc import Sequence
from pathlib import Path

from talk_notes.llm.base import LLMError, common_dir, run_cli


class CodexLLM:
    """Runs `codex exec` in a read-only sandbox in the folder holding the files and returns its last message."""

    def __init__(self, model: str | None = None, executable: str = "codex", timeout: float = 1800):
        self.model = model
        self.executable = executable
        self.timeout = timeout
        self.name = f"Codex ({model})" if model else "Codex"

    def ask(self, prompt: str, files: Sequence[Path] = ()) -> str:
        exe = shutil.which(self.executable)
        if not exe:
            raise LLMError(f"`{self.executable}` CLI not found; install Codex or choose another --llm")
        files = [Path(f).resolve() for f in files]
        cwd = common_dir(files)
        if files:
            listing = "\n".join(f"- {f.relative_to(cwd).as_posix()}" for f in files)
            prompt += f"\n\nRead each of these files from the current folder, including every image:\n{listing}"
        with tempfile.TemporaryDirectory(prefix="talk-notes-codex-") as tmp:
            answer_file = Path(tmp) / "answer.md"
            # The prompt goes in on stdin (`-`): as an argument, a long one could exceed the command-line length limit.
            cmd = [exe, "exec", "--sandbox", "read-only", "-c", 'approval_policy="never"', "--skip-git-repo-check",
                   "--ephemeral", "--color", "never", "-C", str(cwd), "-o", str(answer_file)]
            if self.model:
                cmd += ["--model", self.model]
            cmd.append("-")
            try:
                returncode, stdout, stderr = run_cli(cmd, cwd, prompt, self.timeout)
            except subprocess.TimeoutExpired:
                raise LLMError(f"Codex did not answer within {self.timeout:.0f}s") from None
            if returncode != 0:
                detail = (stderr or stdout).strip()[-500:]
                raise LLMError(f"Codex exited with {returncode}: {detail}")
            answer = answer_file.read_text(encoding="utf-8").strip() if answer_file.exists() else ""
        if not answer:
            raise LLMError("Codex returned an empty answer")
        return answer
