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
    text = path.read_text() if path else files("talk_notes").joinpath("prompts/report.md").read_text()
    return text.replace("{{ISSUES_URL}}", _issues_url())


INPUT_NOTE = """

---

Input: talk.md is the talk's transcript grouped by slide; the slide images it references are also
provided. Output only the report Markdown, with no preamble or closing remarks."""


def write_report(outdir: Path, slides: list[dict], llm: LLM, prompt_file: Path | None) -> Path:
    """Write report.md from talk.md and the slide images. Raises LLMError."""
    log(f"Writing report.md with {llm.name}")
    files = [outdir / "talk.md", *(outdir / s["image"] for s in slides if s.get("image"))]
    report = llm.ask(load_prompt(prompt_file) + INPUT_NOTE, files)
    path = outdir / "report.md"
    path.write_text(report + "\n")
    return path
