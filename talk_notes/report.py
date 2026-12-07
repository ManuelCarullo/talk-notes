from importlib.metadata import PackageNotFoundError, metadata
from importlib.resources import files
from pathlib import Path

from talk_notes.llm import LLM
from talk_notes.util import log

DEFAULT_ISSUES_URL = "https://github.com/ManuelCarullo/talk-notes/issues"


def _issues_url() -> str:
    """The Issues link from the installed package metadata, so forks change it in pyproject.toml."""
    try:
        for entry in metadata("talk-notes").get_all("Project-URL") or []:
            label, _, url = entry.partition(",")
            if label.strip().lower() == "issues":
                return url.strip()
    except PackageNotFoundError:
        pass
    return DEFAULT_ISSUES_URL


def load_prompt(path: Path | None) -> str:
    """The writing instructions: a user file from --prompt, or the bundled default."""
    source = path or files("talk_notes").joinpath("prompts/report.md")
    text = source.read_text(encoding="utf-8")
    return text.replace("{{ISSUES_URL}}", _issues_url())


INPUT_NOTE = """

---

Input: talk.md is the talk's transcript grouped by slide; the slide images it references are also
provided. Output only the report Markdown, with no preamble or closing remarks."""


def generate_report(talk_md: Path, images: list[Path], llm: LLM, prompt: str) -> str:
    """The report's Markdown, from talk.md and the slide images, following `prompt`. Raises LLMError."""
    log(f"Writing report.md with {llm.name}")
    return llm.ask(prompt + INPUT_NOTE, [talk_md, *images]) + "\n"
