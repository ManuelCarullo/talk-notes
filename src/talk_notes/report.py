import base64
import json
import re
import shutil
import subprocess
import urllib.request
from pathlib import Path

from talk_notes.util import log

REPORT_PROMPT = """\
You are turning a recorded tech talk into a reference document that engineers and coding agents
will consult later instead of rewatching the talk. The input is the talk's transcript grouped by
slide, with each slide's image or a description of it. Transcripts come from speech recognition,
so fix obviously misheard technical terms using the slides as ground truth.

Write the report in Markdown with these sections:

1. **Summary**: what the talk is about and its main thesis, in one short paragraph.
2. **Key ideas**: the core concepts and arguments, each with enough explanation to stand alone.
3. **Practices and recommendations**: concrete, actionable guidance the speaker gives, phrased as
   rules a developer or coding agent could follow, with the reasoning behind each.
4. **Examples**: code, configuration, commands, architectures or numbers shown or described.
   Reproduce code and config from the slides verbatim in fenced code blocks.
5. **Pitfalls and trade-offs**: what the speaker warns against and when advice does not apply.
6. **Glossary**: terms, tools and projects mentioned, with one-line definitions.
7. **References**: links, papers, books, tools and people mentioned.

Cite the talk's timestamps (keep the existing timestamp links) next to claims so readers can jump
to the source. Do not add information the talk does not contain; mark your own clarifications as
such. Be dense and specific rather than long.
"""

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


def claude_report(outdir: Path, model: str | None) -> None:
    prompt = (
        REPORT_PROMPT
        + "\nRead talk.md in the current directory and look at every slide image it references "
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


def ollama_report(outdir: Path, text_doc: str, url: str, model: str, num_ctx: int) -> None:
    log(f"Writing report.md with Ollama ({model})")
    report = ollama_chat(url, model, REPORT_PROMPT + "\n---\n\n" + text_doc, None, num_ctx)
    (outdir / "report.md").write_text(report + "\n")
