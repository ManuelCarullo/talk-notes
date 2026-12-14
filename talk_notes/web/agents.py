"""Plain markdown for agents: `/llms.txt` lists the library, `/talks/<id>.md` gives one talk.

Links are root-relative (`/talks/...`): behind a reverse proxy the app can't tell its own public
scheme and host, and an agent that fetched `/llms.txt` resolves them against the same origin.
"""

import json
import re
from pathlib import Path

from talk_notes.util import hms
from talk_notes.web.jobs import Job

SUMMARY_LENGTH = 200
# A markdown link or image target that is relative to the talk folder: not a URL, not absolute, not an anchor.
RELATIVE_TARGET = re.compile(r"(\]\()(?![a-zA-Z][a-zA-Z0-9+.-]*:|/|#)")


def read_meta(root: Path) -> dict:
    path = root / "meta.json"
    try:
        return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    except (OSError, ValueError):
        return {}


def frontmatter(fields: dict) -> str:
    """YAML frontmatter. Every string is written as a JSON string, which YAML reads as a double-quoted scalar."""
    lines = ["---"]
    for key, value in fields.items():
        if value is None or value == "":
            continue
        if isinstance(value, bool | int | float):
            lines.append(f"{key}: {json.dumps(value)}")
        else:
            lines.append(f"{key}: {json.dumps(str(value), ensure_ascii=False)}")
    lines.append("---")
    return "\n".join(lines) + "\n"


def _date(upload_date: str | None) -> str | None:
    """yt-dlp's `20261123` as `2026-11-23`."""
    if upload_date and re.fullmatch(r"\d{8}", upload_date):
        return f"{upload_date[:4]}-{upload_date[4:6]}-{upload_date[6:]}"
    return upload_date


def _absolute_links(text: str, base: str) -> str:
    """Point links relative to the talk folder (`slides/...`) at where the app serves them."""
    return RELATIVE_TARGET.sub(lambda m: m[1] + base, text)


def summary(root: Path, meta: dict) -> str:
    """One line on what the talk is about: the report's first summary sentence, else the description's first line."""
    text = ""
    report = root / "report.md"
    if report.is_file():
        body = report.read_text(encoding="utf-8")
        if m := re.search(r"^##+\s*Summary\s*$\n+(.+?)(?:\n\s*\n|\Z)", body, re.MULTILINE | re.DOTALL):
            text = m[1]
    if not text and meta.get("description"):
        text = meta["description"].strip().splitlines()[0]
    text = re.sub(r"\[\[[^\]]*\]\([^)]*\)\]", "", text)  # timestamp links: [[0:57](https://...)]
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text)  # other links: keep their text
    text = re.sub(r"[*_`]+", "", " ".join(text.split())).strip()
    sentence = re.match(r"(.+?[.!?])(?:\s|$)", text)
    text = sentence[1] if sentence else text
    if len(text) > SUMMARY_LENGTH:
        text = text[:SUMMARY_LENGTH - 1].rsplit(" ", 1)[0] + "…"
    return text


def talk_markdown(job: Job, root: Path) -> str:
    """One talk as markdown: frontmatter, then the report, or the transcript if there is no report."""
    meta = read_meta(root)
    files = f"/talks/{job.id}/files/"
    report, transcript = root / "report.md", root / "talk.md"
    slides = len(list((root / "slides").glob("*.jpg"))) if (root / "slides").is_dir() else 0
    head = frontmatter({
        "id": job.id,
        "title": job.name,
        "channel": meta.get("channel"),
        "uploaded": _date(meta.get("upload_date")),
        "duration": hms(meta["duration"]) if meta.get("duration") else None,
        "source": job.source if job.is_url else None,
        "uploaded_file": None if job.is_url else job.source,
        "added": job.created,
        "summary": summary(root, meta),
        "content": "report" if report.is_file() else "transcript",
        "report": files + "report.md" if report.is_file() else None,
        "transcript": files + "talk.md" if transcript.is_file() else None,
        "slides": slides,
        "page": f"/talks/{job.id}",
    })
    body = report if report.is_file() else transcript
    text = body.read_text(encoding="utf-8") if body.is_file() else ""
    return head + "\n" + _absolute_links(text, files).strip() + "\n"


def readable(root: Path) -> bool:
    return (root / "report.md").is_file() or (root / "talk.md").is_file()


def llms_txt(talks: list[tuple[Job, Path]]) -> str:
    """The library index in the llms.txt format (https://llmstxt.org)."""
    lines = [
        "# Talk notes",
        "",
        ("> Notes on recorded talks: for each talk an LLM-written report (summary, key ideas, timestamps "
        "linking into the video) and a transcript aligned to the slides."),
        "",
        "How to use this library as an agent:",
        "",
        ("1. Find candidate talks in the list below by title, channel, date and summary. Links are relative "
        "to this file's origin."),
        ("2. Fetch a talk's `.md` link. It starts with YAML frontmatter, then the report, or the transcript "
        "if the talk has no report (`content` says which)."),
        ("3. For exact quotes, or detail the report leaves out, fetch the `transcript` URL from the "
        "frontmatter: the full speech under each slide, with slide images (JPEG) you can fetch."),
        "4. Timestamps in reports link into the source video at that moment.",
        ("5. When you use what a talk says, cite its title and speaker with the talk's URL (`page` in the "
        "frontmatter, or the `.md` link), and the timestamp where you have one. Reports are LLM-written "
        "summaries; check the transcript before relying on a detail."),
        "",
        ("Frontmatter fields: `id`; `title`; `channel` (the uploader, often the conference); `uploaded` "
        "(the video's upload date); `duration`; `source` (the video URL) or `uploaded_file`; `added` (when "
        "it was added here); `summary` (one line); `content` (`report` or `transcript`); `report` and "
        "`transcript` (URLs of the raw files); `slides` (how many); `page` (the talk's web page)."),
        "",
        "## Talks",
        "",
    ]
    for job, root in talks:
        meta = read_meta(root)
        details = [v for v in (meta.get("channel"), _date(meta.get("upload_date"))) if v]
        line = f"- [{job.name}](/talks/{job.id}.md)"
        note = " · ".join(details)
        if text := summary(root, meta):
            note = f"{note}: {text}" if note else text
        lines.append(f"{line}: {note}" if note else line)
    if not talks:
        lines.append("No talks yet.")
    return "\n".join(lines) + "\n"


def archive_index(talks: list[tuple[Job, Path, str]]) -> str:
    """`index.md` of the library archive: each talk with its folder, linked to its report or transcript."""
    lines = [
        "# Talk notes",
        "",
        ("Each talk is a folder: `report.md` (LLM-written summary, key ideas, timestamps linking into the video), "
         "`talk.md` (the transcript aligned to the slides), `slides/` (JPEG), `meta.json` (the video's metadata) "
         "and `talk-notes.log` (how it was processed). Links below are relative to this file."),
        "",
        "## Talks",
        "",
    ]
    for job, root, folder in talks:
        meta = read_meta(root)
        target = "report.md" if (root / "report.md").is_file() else "talk.md"
        details = [v for v in (meta.get("channel"), _date(meta.get("upload_date"))) if v]
        if job.is_url:
            details.append(job.source)
        note = " · ".join(details)
        if text := summary(root, meta):
            note = f"{note}: {text}" if note else text
        line = f"- [{job.name}]({folder}/{target})"
        lines.append(f"{line}: {note}" if note else line)
    if not talks:
        lines.append("No talks yet.")
    return "\n".join(lines) + "\n"
