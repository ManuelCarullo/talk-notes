import base64
import json
import re
import shutil
import subprocess
import urllib.request
from importlib.metadata import PackageNotFoundError, metadata
from importlib.resources import files
from pathlib import Path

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


SLIDE_PROMPT = """\
This is a slide from a tech talk. Transcribe all text on it exactly, keeping its structure
(headings, bullets, code blocks). Then describe any diagram, chart or image in one or two
sentences. If the frame shows no slide (only the speaker or audience), answer just: NO SLIDE.
"""


def run_claude(prompt: str, cwd: Path, model: str | None) -> str:
    """Run `claude -p` read-only in `cwd` and return what it prints."""
    if not shutil.which("claude"):
        raise SystemExit("`claude` CLI not found; install Claude Code or use the ollama backend")
    cmd = ["claude", "-p", prompt, "--allowedTools", "Read"]
    if model:
        cmd += ["--model", model]
    result = subprocess.run(cmd, cwd=cwd, check=True, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, text=True)
    return result.stdout.strip()


def claude_report(outdir: Path, model: str | None, prompt_file: Path | None) -> None:
    prompt = (
        load_prompt(prompt_file)
        + "\n\n---\n\nInput: read talk.md in the current directory and look at every slide image it references "
        "(slides/*.jpg). Then output only the report Markdown, with no preamble or closing remarks."
    )
    log("Writing report.md with Claude Code")
    report = run_claude(prompt, outdir, model)
    if not report:
        raise SystemExit("Claude Code returned an empty report")
    (outdir / "report.md").write_text(report + "\n")


def ollama_chat(url: str, model: str, content: str, images: list[str] | None, num_ctx: int) -> str:
    message = {"role": "user", "content": content}
    if images:
        message["images"] = images
    body = json.dumps({"model": model, "messages": [message], "stream": False, "options": {"num_ctx": num_ctx}})
    req = urllib.request.Request(f"{url.rstrip('/')}/api/chat", body.encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=3600) as resp:
        text = json.loads(resp.read())["message"]["content"]
    return re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()


def describe_slides(outdir: Path, slides: list[dict], url: str, model: str) -> None:
    """Ask a local vision model for each slide's text and content; cached in slides.json."""
    todo = [s for s in slides if not s.get("description")]
    for n, slide in enumerate(todo, 1):
        log(f"  Describing slide {slide['index']} ({n}/{len(todo)}) with {model}")
        image = base64.b64encode((outdir / slide["image"]).read_bytes()).decode()
        slide["description"] = ollama_chat(url, model, SLIDE_PROMPT, [image], num_ctx=8192)
        (outdir / "slides.json").write_text(json.dumps(slides, indent=2))


def ollama_report(outdir: Path, text_doc: str, url: str, model: str, num_ctx: int, prompt_file: Path | None) -> None:
    log(f"Writing report.md with Ollama ({model})")
    prompt = load_prompt(prompt_file) + "\n\n---\n\nInput: the talk follows. Output only the report Markdown.\n\n"
    report = ollama_chat(url, model, prompt + text_doc, None, num_ctx)
    (outdir / "report.md").write_text(report + "\n")
