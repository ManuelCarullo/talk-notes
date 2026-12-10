from importlib.metadata import PackageNotFoundError, metadata
from importlib.resources import files
from pathlib import Path

from talk_notes.llm import LLM, ContextLengthError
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

# For a model that reads only text (--no-report-images).
TEXT_ONLY_NOTE = """

---

Input: talk.md is the talk's transcript grouped by slide. The slide images it references are not
provided: work from the transcript alone, and don't describe or guess what the slides show. Output
only the report Markdown, with no preamble or closing remarks."""


# Smaller slide images to retry with when a talk's slides don't fit the model's context window, or
# leave too little of it for the answer, as with a local model limited to 32k tokens. 512 px takes
# about a quarter of the tokens and stays readable for most slide text; 768 px often fits the slides
# but leaves too little room for a full report.
SMALLER_IMAGE_SIDES = (512,)


def generate_report(talk_md: Path, images: list[Path], llm: LLM, prompt: str, text_only: bool = False) -> str:
    """The report's Markdown, from talk.md and the slide images, following `prompt`. `text_only` leaves
    the images out, for a model that reads only text.

    If the request is too large for the model's context window, it is retried with smaller images
    (where the backend can shrink them) and finally from the transcript alone. Raises LLMError."""
    log(f"Writing report.md with {llm.name}" + (", from the transcript only" if text_only else ""))
    if not text_only and images:
        try:
            return llm.ask(prompt + INPUT_NOTE, [talk_md, *images]) + "\n"
        except ContextLengthError as e:
            log(f"  Doesn't fit the model's context: {e}")
        for side in SMALLER_IMAGE_SIDES:
            if getattr(llm, "max_image_side", 0) <= side:
                continue
            llm.max_image_side = side
            log(f"  Retrying with the slides at {side} px")
            try:
                return llm.ask(prompt + INPUT_NOTE, [talk_md, *images]) + "\n"
            except ContextLengthError as e:
                log(f"  Still doesn't fit: {e}")
        log("  Retrying from the transcript only, without the slides")
        text_only = True
    if text_only:
        return llm.ask(prompt + TEXT_ONLY_NOTE, [talk_md]) + "\n"
    return llm.ask(prompt + INPUT_NOTE, [talk_md, *images]) + "\n"
