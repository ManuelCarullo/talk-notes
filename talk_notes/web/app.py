"""The web app: submit a talk (URL or upload), follow its progress, read its notes."""

import os
import re
import shutil
import tempfile
import zipfile
from collections.abc import Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from importlib.resources import files
from pathlib import Path
from typing import Annotated
from urllib.parse import urlencode, urlsplit

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import (
    FileResponse,
    HTMLResponse,
    PlainTextResponse,
    RedirectResponse,
)
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from markdown_it import MarkdownIt
from starlette.background import BackgroundTask

from talk_notes.web.agents import archive_index, llms_txt, readable, talk_markdown
from talk_notes.web.jobs import (
    DONE,
    FAILED,
    QUEUED,
    RUNNING,
    Job,
    Library,
    Worker,
    split_model,
    talk_notes_command,
)
from talk_notes.web.models import Catalog

HERE = files("talk_notes.web")
CHUNK = 1024 * 1024
# What a talk folder offers to read in the browser, in tab order.
DOCUMENTS = {"report.md": "Report", "talk.md": "Transcript"}


@dataclass
class Settings:
    data: Path
    # The model choice, `backend` or `backend:model`, when there are no others. None: no LLM, so no auto
    # crop and no reports.
    llm: str | None = "anthropic"
    max_upload_mb: int = 4096
    # Model choices offered for the report and the auto crop, the first one the default: a list, or a
    # function giving the current one (suggestions change as model lists are read). Empty offers only `llm`.
    models: list[str] | Callable[[], list[str]] = field(default_factory=list)
    catalog: Catalog = field(default_factory=lambda: Catalog(fetch=lambda provider: None, background=False))

    def choices(self) -> list[str]:
        """The model choices for the report."""
        if self.llm is None:
            return []
        return (self.models() if callable(self.models) else self.models) or [self.llm]

    def crop_choices(self, choices: list[str]) -> list[str]:
        """The choices that can find the slide area: all but those known to read only text."""
        return [c for c in choices if self.catalog.vision(c) is not False]


def _markdown() -> MarkdownIt:
    # Reports come from an LLM: no raw HTML, and markdown-it refuses javascript: links.
    return MarkdownIt("commonmark", {"html": False, "linkify": False}).enable("table")


def _safe_name(filename: str) -> str:
    """An uploaded file's name without directories or characters that need quoting."""
    name = Path(filename.replace("\\", "/")).name
    name = re.sub(r"[^\w.\- ]+", "_", name).strip(" .")
    return name or "video"


def _inside(root: Path, rel: str) -> Path:
    path = (root / rel).resolve()
    if not path.is_relative_to(root.resolve()) or not path.is_file():
        raise HTTPException(404)
    return path


def folder_name(job: Job) -> str:
    """A talk's folder in the library archive: its title made safe for file names, then its id, which keeps
    two talks of the same title apart."""
    slug = re.sub(r"[^\w\-]+", "-", job.name.lower()).strip("-")[:60].rstrip("-")
    return f"{slug}-{job.id}" if slug else job.id


def zip_response(filename: str, write: Callable[[zipfile.ZipFile], None]) -> FileResponse:
    """A zip built by `write` in a temporary file, deleted once it has been sent."""
    fd, tmp = tempfile.mkstemp(suffix=".zip")
    try:
        with open(fd, "wb") as out, zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zf:
            write(zf)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return FileResponse(tmp, filename=filename, media_type="application/zip",
                        background=BackgroundTask(Path(tmp).unlink, missing_ok=True))


def _version() -> str:
    try:
        return version("talk-notes")
    except PackageNotFoundError:  # running from a source tree that was never installed
        return "unknown"


def create_app(settings: Settings, command=None, start_worker: bool = True) -> FastAPI:
    library = Library(settings.data)
    command = command or (lambda job: talk_notes_command(library, job, next(iter(settings.choices()), None)))
    worker = Worker(library, command)
    templates = Jinja2Templates(directory=str(HERE / "templates"))
    templates.env.globals["version"] = _version()
    md = _markdown()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if start_worker:
            worker.start()
        yield
        worker.stop()

    app = FastAPI(title="talk-notes", lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.state.library = library
    app.state.worker = worker
    app.mount("/static", StaticFiles(directory=str(HERE / "static")), name="static")

    def job_or_404(job_id: str) -> Job:
        job = library.get(job_id) if re.fullmatch(r"[0-9a-f]{12}", job_id) else None
        if job is None:
            raise HTTPException(404)
        return job

    def page(request: Request, name: str, **context) -> HTMLResponse:
        settings.catalog.refresh_if_due()
        choices = settings.choices()
        crop_choices = settings.crop_choices(choices)
        return templates.TemplateResponse(request, name, {"reports": settings.llm is not None,
                                                          "model_groups": settings.catalog.groups(choices),
                                                          "crop_groups": settings.catalog.groups(crop_choices),
                                                          "settings_choices": choices,
                                                          "crop_choices": crop_choices,
                                                          "default_model": choices[0] if choices else None,
                                                          "model_label": settings.catalog.describe,
                                                          **context})

    def parse_options(transcript: str, report: bool, language: str, llm: str, crop_llm: str) -> dict | str:
        """A talk's settings from the form, as stored in its job, or the message saying what is wrong."""
        language = language.strip().lower()
        if language and not re.fullmatch(r"[a-z]{2,3}", language):
            return "Language must be a code like en or de."
        choices = settings.choices()
        crop_choices = settings.crop_choices(choices)
        if llm and llm not in choices or crop_llm and crop_llm not in crop_choices:
            return "Choose one of the offered models."
        options = {"transcript": "captions" if transcript == "captions" else "whisper",
                   "report": report and settings.llm is not None, "language": language or None}
        if choices:
            llm = llm or choices[0]
            # No model that reads images: no auto crop (None), and the report from the transcript alone.
            options |= {"llm": llm, "crop_llm": crop_llm or next(iter(crop_choices), None),
                        "report_images": settings.catalog.vision(llm) is not False}
        return options

    def add_talk(zf: zipfile.ZipFile, job: Job, folder: str) -> None:
        """A talk folder, without its media, and its log as `talk-notes.log`."""
        root = library.talk_dir(job.id)
        for p in sorted(root.rglob("*")):
            if p.is_file() and "media" not in p.relative_to(root).parts:
                zf.write(p, f"{folder}/{p.relative_to(root).as_posix()}")
        if library.log_path(job.id).is_file():
            zf.writestr(f"{folder}/talk-notes.log", library.log_text(job.id) + "\n")

    @app.get("/", response_class=HTMLResponse)
    def index(request: Request, error: str | None = None):
        return page(request, "index.html", jobs=library.list(), error=error, max_upload_mb=settings.max_upload_mb)

    @app.post("/talks")
    def submit(url: Annotated[str, Form()] = "", video: Annotated[UploadFile | None, File()] = None,
               transcript: Annotated[str, Form()] = "whisper", report: Annotated[bool, Form()] = False,
               language: Annotated[str, Form()] = "", llm: Annotated[str, Form()] = "",
               crop_llm: Annotated[str, Form()] = ""):
        url = url.strip()
        has_file = video is not None and bool(video.filename)
        if bool(url) == has_file:
            return RedirectResponse("/?error=Paste+a+link+or+choose+a+video+file,+not+both.", status_code=303)
        if url and urlsplit(url).scheme not in ("http", "https"):
            return RedirectResponse("/?error=The+link+must+start+with+http://+or+https://.", status_code=303)
        options = parse_options(transcript, report, language, llm, crop_llm)
        if isinstance(options, str):
            return RedirectResponse(f"/?{urlencode({'error': options})}", status_code=303)

        job_id = library.new_id()
        if has_file:
            name = _safe_name(video.filename)
            target = library.upload_dir(job_id)
            target.mkdir(parents=True)
            limit, size = settings.max_upload_mb * CHUNK, 0
            with (target / name).open("wb") as out:
                while chunk := video.file.read(CHUNK):
                    size += len(chunk)
                    if size > limit:
                        break
                    out.write(chunk)
            if size > limit:
                shutil.rmtree(target, ignore_errors=True)
                return RedirectResponse(f"/?error=The+video+is+larger+than+{settings.max_upload_mb}+MB.",
                                        status_code=303)
            library.add(job_id, name, upload=True, options=options)
        elif existing := library.find_url(url):
            return RedirectResponse(f"/talks/{existing.id}?existing=1", status_code=303)
        else:
            library.add(job_id, url, upload=False, options=options)
        return RedirectResponse(f"/talks/{job_id}", status_code=303)

    # Before /talks/{job_id}, which would otherwise take `<id>.md` as the id.
    @app.get("/talks/{job_id}.md")
    def talk_md(job_id: str):
        job = job_or_404(job_id)
        root = library.talk_dir(job.id)
        if job.status != DONE or not readable(root):
            raise HTTPException(404)
        return PlainTextResponse(talk_markdown(job, root), media_type="text/markdown; charset=utf-8")

    @app.get("/llms.txt")
    def llms():
        talks = [(job, library.talk_dir(job.id)) for job in library.list() if job.status == DONE]
        return PlainTextResponse(llms_txt([(job, root) for job, root in talks if readable(root)]),
                                 media_type="text/markdown; charset=utf-8")

    @app.get("/talks/{job_id}", response_class=HTMLResponse)
    def talk(request: Request, job_id: str, doc: str | None = None, existing: bool = False,
             error: str | None = None):
        job = job_or_404(job_id)
        root = library.talk_dir(job.id)
        docs = {name: label for name, label in DOCUMENTS.items() if (root / name).is_file()}
        slides = sorted(p.name for p in (root / "slides").glob("*.jpg")) if (root / "slides").is_dir() else []
        has_log = library.log_path(job.id).is_file()
        active = job.status in (QUEUED, RUNNING)
        if not (doc in docs or (doc == "slides" and slides) or (doc == "log" and has_log)):
            doc = next(iter(docs), "slides" if slides else "log" if has_log and not active else None)
        html = md.render((root / doc).read_text(encoding="utf-8")) if doc in docs else None
        return page(request, "talk.html", job=job, docs=docs, doc=doc, html=html, slides=slides, existing=existing,
                    error=error, has_log=has_log,
                    position=library.queue_position(job) if job.status == QUEUED else 0,
                    log=library.log_text(job.id) if doc == "log" else
                    library.log_tail(job.id) if job.status in (RUNNING, FAILED) else "",
                    active=active, can_retry=job.status == FAILED and (
                        job.is_url or library.upload_dir(job.id).is_dir()))

    @app.get("/talks/{job_id}/log")
    def talk_log(job_id: str):
        job = job_or_404(job_id)
        if not library.log_path(job.id).is_file():
            raise HTTPException(404)
        return PlainTextResponse(library.log_text(job.id) + "\n")

    @app.get("/talks/{job_id}/files/{path:path}")
    def talk_file(job_id: str, path: str):
        job = job_or_404(job_id)
        return FileResponse(_inside(library.talk_dir(job.id), path))

    @app.get("/talks/{job_id}/download")
    def download(job_id: str):
        job = job_or_404(job_id)
        root = library.talk_dir(job.id)
        if job.status not in (DONE, FAILED) or not root.is_dir():
            raise HTTPException(404)
        name = re.sub(r"[^\w\-]+", "-", job.name).strip("-")[:60] or job.id
        return zip_response(f"{name}.zip", lambda zf: add_talk(zf, job, job.id))

    @app.get("/library.zip")
    def library_zip():
        """Every finished talk in one archive, each in a folder of its own, with an index."""
        talks = [(job, library.talk_dir(job.id)) for job in library.list() if job.status == DONE]
        talks = [(job, root) for job, root in talks if readable(root)]
        folders = {job.id: folder_name(job) for job, _ in talks}

        def write(zf: zipfile.ZipFile) -> None:
            zf.writestr("talk-notes/index.md", archive_index([(job, root, folders[job.id]) for job, root in talks]))
            for job, _ in talks:
                add_talk(zf, job, f"talk-notes/{folders[job.id]}")

        return zip_response(f"talk-notes-{datetime.now(UTC):%Y-%m-%d}.zip", write)

    @app.post("/talks/{job_id}/retry")
    def retry(job_id: str, settings_: Annotated[bool, Form(alias="settings")] = False,
              transcript: Annotated[str, Form()] = "whisper", report: Annotated[bool, Form()] = False,
              language: Annotated[str, Form()] = "", llm: Annotated[str, Form()] = "",
              crop_llm: Annotated[str, Form()] = ""):
        """Run a failed talk again: with its settings, or with those from the form when it sends `settings`.
        The talk folder's manifest reruns only the steps whose settings changed."""
        job = job_or_404(job_id)
        if job.status != FAILED:
            return RedirectResponse(f"/talks/{job.id}", status_code=303)
        options = None
        if settings_:
            options = parse_options(transcript, report, language, llm, crop_llm)
            if isinstance(options, str):
                return RedirectResponse(f"/talks/{job.id}?{urlencode({'error': options})}", status_code=303)
        library.requeue(job.id, options)
        return RedirectResponse(f"/talks/{job.id}", status_code=303)

    @app.post("/talks/{job_id}/delete")
    def delete(job_id: str):
        job = job_or_404(job_id)
        if job.status == RUNNING:
            raise HTTPException(409, "The talk is being processed; delete it once it has finished.")
        library.delete(job.id)
        return RedirectResponse("/", status_code=303)

    @app.get("/healthz")
    def healthz():
        return {"ok": True, "worker": worker.is_alive() or not start_worker}

    return app


def serve(argv: list[str] | None = None) -> None:
    import argparse

    import uvicorn

    p = argparse.ArgumentParser(prog="talk-notes serve",
                                description="Run the talk-notes web app: submit talks, follow them, read the notes.")
    p.add_argument("--data", type=Path, default=Path(os.environ.get("TALK_NOTES_DATA", "talk-notes-data")),
                   help="folder for the talks, logs, uploads and database (env TALK_NOTES_DATA)")
    p.add_argument("--host", default="127.0.0.1", help="address to listen on (0.0.0.0 in a container)")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--llm", default=os.environ.get("TALK_NOTES_WEB_LLM"),
                   help="LLM backend for the auto crop and reports, or 'none' for neither (env TALK_NOTES_WEB_LLM; "
                        "default: the first suggested model, else anthropic)")
    p.add_argument("--models", default=os.environ.get("TALK_NOTES_WEB_MODELS", ""),
                   help="comma-separated model choices offered for the report and crop, each `backend:model`, "
                        "e.g. anthropic:claude-sonnet-5-5,openai:google/gemini-3.5-flash-lite; the first is "
                        "the default (env TALK_NOTES_WEB_MODELS; default: suggested models for the API keys and "
                        "providers set, else only --llm with its default model)")
    p.add_argument("--max-upload-mb", type=int, default=int(os.environ.get("TALK_NOTES_MAX_UPLOAD_MB", "4096")))
    args = p.parse_args(argv)
    from talk_notes.llm import LLMError, backends, is_openai_compatible

    try:
        names = backends()
    except LLMError as e:
        p.error(str(e))
    explicit = args.llm is not None
    args.llm = args.llm or "anthropic"
    if args.llm != "none" and args.llm not in names:
        p.error(f"--llm must be one of {', '.join(names)} or none")
    models = [m.strip() for m in args.models.split(",") if m.strip()] if args.llm != "none" else []
    for choice in models:
        backend, model = split_model(choice)
        if backend not in names:
            p.error(f"--models: {choice!r} must start with one of {', '.join(names)}")
        if is_openai_compatible(backend) and not model:
            p.error(f"--models: {choice!r} needs a model, e.g. {backend}:gpt-6-luna")
    catalog = Catalog()

    def suggested() -> list[str]:
        found = catalog.suggestions()
        if not found or explicit and not any(split_model(m)[0] == args.llm for m in found):
            return [args.llm, *found]
        if explicit:  # the chosen backend's suggestions first, so the default is one of them
            found.sort(key=lambda m: split_model(m)[0] != args.llm)
        return found

    llm = None if args.llm == "none" else args.llm
    settings = Settings(args.data, llm, args.max_upload_mb, models or suggested, catalog)
    uvicorn.run(create_app(settings), host=args.host, port=args.port, proxy_headers=True)


__all__ = ["DONE", "FAILED", "QUEUED", "RUNNING", "Settings", "create_app", "serve"]
