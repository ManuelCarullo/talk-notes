"""The web app: submit a talk (URL or upload), follow its progress, read its notes."""

import os
import re
import shutil
import tempfile
import zipfile
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from importlib.resources import files
from pathlib import Path
from typing import Annotated
from urllib.parse import urlsplit

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from markdown_it import MarkdownIt
from starlette.background import BackgroundTask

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

HERE = files("talk_notes.web")
CHUNK = 1024 * 1024
# What a talk folder offers to read in the browser, in tab order.
DOCUMENTS = {"report.md": "Report", "talk.md": "Transcript"}


@dataclass
class Settings:
    data: Path
    # The default model choice, `backend` or `backend:model`. None: no LLM, so no auto crop and no reports.
    llm: str | None = "anthropic"
    max_upload_mb: int = 4096
    # Model choices offered for the report and the auto crop; empty offers only `llm`.
    models: list[str] = field(default_factory=list)

    def choices(self) -> list[str]:
        if self.llm is None:
            return []
        return self.models or [self.llm]


PROVIDERS = {"anthropic": "Claude API", "claude": "Claude Code", "codex": "Codex", "ollama": "Ollama"}


def provider_label(backend: str) -> str:
    """A backend's name for people: for `openai`, the API it is pointed at."""
    if backend != "openai":
        return PROVIDERS.get(backend, backend)
    host = urlsplit(os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1").hostname or ""
    if host.endswith("openrouter.ai"):
        return "OpenRouter"
    if host.endswith("api.openai.com"):
        return "OpenAI"
    if host.endswith("googleapis.com"):
        return "Gemini"
    return host or "OpenAI-compatible API"


def model_groups(choices: list[str]) -> list[tuple[str, list[tuple[str, str]]]]:
    """The choices as (provider, [(choice, model label)]) in their configured order, for <optgroup>s."""
    groups: dict[str, list[tuple[str, str]]] = {}
    for choice in choices:
        backend, model = split_model(choice)
        groups.setdefault(provider_label(backend), []).append((choice, model or "default model"))
    return list(groups.items())


def model_label(choice: str | None) -> str | None:
    if not choice:
        return None
    backend, model = split_model(choice)
    return f"{model or 'default model'} ({provider_label(backend)})"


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


def create_app(settings: Settings, command=None, start_worker: bool = True) -> FastAPI:
    library = Library(settings.data)
    command = command or (lambda job: talk_notes_command(library, job, settings.llm))
    worker = Worker(library, command)
    templates = Jinja2Templates(directory=str(HERE / "templates"))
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
        return templates.TemplateResponse(request, name, {"reports": settings.llm is not None,
                                                          "model_groups": model_groups(settings.choices()),
                                                          "settings_choices": settings.choices(),
                                                          "default_model": settings.llm, "model_label": model_label,
                                                          **context})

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
        language = language.strip().lower()
        if language and not re.fullmatch(r"[a-z]{2,3}", language):
            return RedirectResponse("/?error=Language+must+be+a+code+like+en+or+de.", status_code=303)
        choices = settings.choices()
        if any(c and c not in choices for c in (llm, crop_llm)):
            return RedirectResponse("/?error=Choose+one+of+the+offered+models.", status_code=303)
        options = {"transcript": "captions" if transcript == "captions" else "whisper",
                   "report": report and settings.llm is not None, "language": language or None}
        if choices:
            options |= {"llm": llm or settings.llm, "crop_llm": crop_llm or settings.llm}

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
        else:
            library.add(job_id, url, upload=False, options=options)
        return RedirectResponse(f"/talks/{job_id}", status_code=303)

    @app.get("/talks/{job_id}", response_class=HTMLResponse)
    def talk(request: Request, job_id: str, doc: str | None = None):
        job = job_or_404(job_id)
        root = library.talk_dir(job.id)
        docs = {name: label for name, label in DOCUMENTS.items() if (root / name).is_file()}
        slides = sorted(p.name for p in (root / "slides").glob("*.jpg")) if (root / "slides").is_dir() else []
        if not (doc in docs or (doc == "slides" and slides)):
            doc = next(iter(docs), "slides" if slides else None)
        html = md.render((root / doc).read_text(encoding="utf-8")) if doc in docs else None
        return page(request, "talk.html", job=job, docs=docs, doc=doc, html=html, slides=slides,
                    position=library.queue_position(job) if job.status == QUEUED else 0,
                    log=library.log_tail(job.id) if job.status in (RUNNING, FAILED) else "",
                    active=job.status in (QUEUED, RUNNING), can_retry=job.status == FAILED and (
                        job.is_url or library.upload_dir(job.id).is_dir()))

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
        fd, tmp = tempfile.mkstemp(suffix=".zip")
        with open(fd, "wb") as out, zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zf:
            for p in sorted(root.rglob("*")):
                if p.is_file() and "media" not in p.relative_to(root).parts:
                    zf.write(p, Path(job.id, p.relative_to(root)).as_posix())
        name = re.sub(r"[^\w\-]+", "-", job.name).strip("-")[:60] or job.id
        return FileResponse(tmp, filename=f"{name}.zip", media_type="application/zip",
                            background=BackgroundTask(Path(tmp).unlink, missing_ok=True))

    @app.post("/talks/{job_id}/retry")
    def retry(job_id: str):
        job = job_or_404(job_id)
        if job.status == FAILED:
            library.requeue(job.id)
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
    import os

    import uvicorn

    p = argparse.ArgumentParser(prog="talk-notes serve",
                                description="Run the talk-notes web app: submit talks, follow them, read the notes.")
    p.add_argument("--data", type=Path, default=Path(os.environ.get("TALK_NOTES_DATA", "talk-notes-data")),
                   help="folder for the talks, logs, uploads and database (env TALK_NOTES_DATA)")
    p.add_argument("--host", default="127.0.0.1", help="address to listen on (0.0.0.0 in a container)")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--llm", default=os.environ.get("TALK_NOTES_WEB_LLM", "anthropic"),
                   help="LLM backend for the auto crop and reports, or 'none' for neither (env TALK_NOTES_WEB_LLM)")
    p.add_argument("--models", default=os.environ.get("TALK_NOTES_WEB_MODELS", ""),
                   help="comma-separated model choices offered for the report and crop, each `backend:model`, "
                        "e.g. anthropic:claude-sonnet-5-5,openai:google/gemini-3.5-flash-lite; the first is "
                        "the default (env TALK_NOTES_WEB_MODELS; default: only --llm with its default model)")
    p.add_argument("--max-upload-mb", type=int, default=int(os.environ.get("TALK_NOTES_MAX_UPLOAD_MB", "4096")))
    args = p.parse_args(argv)
    from talk_notes.llm import ADAPTERS

    if args.llm != "none" and args.llm not in ADAPTERS:
        p.error(f"--llm must be one of {', '.join(sorted(ADAPTERS))} or none")
    models = [m.strip() for m in args.models.split(",") if m.strip()] if args.llm != "none" else []
    for choice in models:
        backend, model = split_model(choice)
        if backend not in ADAPTERS:
            p.error(f"--models: {choice!r} must start with one of {', '.join(sorted(ADAPTERS))}")
        if backend == "openai" and not model:
            p.error(f"--models: {choice!r} needs a model, e.g. openai:gpt-6-luna")
    llm = None if args.llm == "none" else (models[0] if models else args.llm)
    settings = Settings(args.data, llm, args.max_upload_mb, models)
    uvicorn.run(create_app(settings), host=args.host, port=args.port, proxy_headers=True)


__all__ = ["DONE", "FAILED", "QUEUED", "RUNNING", "Settings", "create_app", "serve"]
