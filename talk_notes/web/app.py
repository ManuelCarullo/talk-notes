"""The web app: submit a talk (URL or upload), follow its progress, read its notes."""

import re
import shutil
import tempfile
import zipfile
from contextlib import asynccontextmanager
from dataclasses import dataclass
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
    talk_notes_command,
)

HERE = files("talk_notes.web")
CHUNK = 1024 * 1024
# What a talk folder offers to read in the browser, in tab order.
DOCUMENTS = {"report.md": "Report", "talk.md": "Transcript"}


@dataclass
class Settings:
    data: Path
    llm: str | None = "anthropic"  # None: no LLM, so no auto crop and no reports
    max_upload_mb: int = 4096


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
        return templates.TemplateResponse(request, name, {"reports": settings.llm is not None, **context})

    @app.get("/", response_class=HTMLResponse)
    def index(request: Request, error: str | None = None):
        return page(request, "index.html", jobs=library.list(), error=error, max_upload_mb=settings.max_upload_mb)

    @app.post("/talks")
    def submit(url: Annotated[str, Form()] = "", video: Annotated[UploadFile | None, File()] = None,
               transcript: Annotated[str, Form()] = "whisper", report: Annotated[bool, Form()] = False,
               language: Annotated[str, Form()] = ""):
        url = url.strip()
        has_file = video is not None and bool(video.filename)
        if bool(url) == has_file:
            return RedirectResponse("/?error=Paste+a+link+or+choose+a+video+file,+not+both.", status_code=303)
        if url and urlsplit(url).scheme not in ("http", "https"):
            return RedirectResponse("/?error=The+link+must+start+with+http://+or+https://.", status_code=303)
        language = language.strip().lower()
        if language and not re.fullmatch(r"[a-z]{2,3}", language):
            return RedirectResponse("/?error=Language+must+be+a+code+like+en+or+de.", status_code=303)
        options = {"transcript": "captions" if transcript == "captions" else "whisper",
                   "report": report and settings.llm is not None, "language": language or None}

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
    p.add_argument("--max-upload-mb", type=int, default=int(os.environ.get("TALK_NOTES_MAX_UPLOAD_MB", "4096")))
    args = p.parse_args(argv)
    from talk_notes.llm import ADAPTERS

    if args.llm != "none" and args.llm not in ADAPTERS:
        p.error(f"--llm must be one of {', '.join(sorted(ADAPTERS))} or none")
    settings = Settings(args.data, None if args.llm == "none" else args.llm, args.max_upload_mb)
    uvicorn.run(create_app(settings), host=args.host, port=args.port, proxy_headers=True)


__all__ = ["DONE", "FAILED", "QUEUED", "RUNNING", "Settings", "create_app", "serve"]
