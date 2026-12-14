"""The web app's talks and their processing queue.

Every talk submitted through the web is a job in a SQLite database in the data folder. One worker
thread runs the jobs in order, each as a `talk-notes` subprocess writing its talk folder to
`<data>/talks/<id>/` and its output to `<data>/logs/<id>.log`. Uploaded videos wait in
`<data>/uploads/<id>/` and are deleted once their job ends.
"""

import json
import re
import secrets
import shutil
import sqlite3
import subprocess
import sys
import threading
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

QUEUED, RUNNING, DONE, FAILED = "queued", "running", "done", "failed"

SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY,
    created TEXT NOT NULL,
    owner TEXT,               -- who submitted it; NULL means the shared library
    source TEXT NOT NULL,     -- URL, or the uploaded file's name
    upload INTEGER NOT NULL,  -- 1 if source is a file in uploads/<id>/
    options TEXT NOT NULL,    -- JSON: transcript, report, language, llm, crop_llm, report_images
    status TEXT NOT NULL,
    title TEXT,
    error TEXT,
    started TEXT,
    finished TEXT
);
CREATE INDEX IF NOT EXISTS jobs_created ON jobs (created);
"""


YOUTUBE_HOSTS = {"youtube.com", "www.youtube.com", "m.youtube.com", "music.youtube.com", "youtube-nocookie.com",
                 "www.youtube-nocookie.com"}


def video_key(url: str) -> str:
    """What identifies the video behind a link, so links that differ only in extra parameters
    (`&t=`, `&list=`, `?si=`) or form (youtu.be, /shorts/, /live/, /embed/) count as the same talk."""
    parts = urlsplit(url.strip())
    host = (parts.hostname or "").lower()
    video_id = None
    if host == "youtu.be":
        video_id = parts.path.strip("/").split("/")[0]
    elif host in YOUTUBE_HOSTS:
        if parts.path == "/watch":
            video_id = parse_qs(parts.query).get("v", [""])[0]
        elif m := re.fullmatch(r"/(?:shorts|live|embed|v)/([^/]+)/?", parts.path):
            video_id = m[1]
    if video_id:
        return f"youtube:{video_id}"
    return url.strip()


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


@dataclass
class Job:
    id: str
    created: str
    owner: str | None
    source: str
    upload: bool
    options: dict
    status: str
    title: str | None
    error: str | None
    started: str | None
    finished: str | None

    @property
    def name(self) -> str:
        return self.title or self.source

    @property
    def is_url(self) -> bool:
        return not self.upload


class Library:
    """The data folder: the job database, talk folders, logs and pending uploads."""

    def __init__(self, data: Path):
        self.data = data.resolve()
        for sub in ("talks", "logs", "uploads"):
            (self.data / sub).mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._db = sqlite3.connect(self.data / "talk-notes-web.sqlite", check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._db.executescript(SCHEMA)
        self.changed = threading.Condition()

    # --- paths ------------------------------------------------------------------------------

    def talk_dir(self, job_id: str) -> Path:
        return self.data / "talks" / job_id

    def log_path(self, job_id: str) -> Path:
        return self.data / "logs" / f"{job_id}.log"

    def upload_dir(self, job_id: str) -> Path:
        return self.data / "uploads" / job_id

    # --- jobs -------------------------------------------------------------------------------

    def _execute(self, sql: str, args: tuple = ()) -> list[sqlite3.Row]:
        with self._lock, self._db:
            return self._db.execute(sql, args).fetchall()

    @staticmethod
    def _job(row: sqlite3.Row) -> Job:
        values = dict(row)
        values["upload"] = bool(values["upload"])
        values["options"] = json.loads(values["options"])
        return Job(**values)

    def new_id(self) -> str:
        return secrets.token_hex(6)

    def add(self, job_id: str, source: str, upload: bool, options: dict, owner: str | None = None) -> Job:
        self._execute("INSERT INTO jobs (id, created, owner, source, upload, options, status) VALUES (?, ?, ?, ?, ?, ?, ?)",
                      (job_id, _now(), owner, source, int(upload), json.dumps(options), QUEUED))
        with self.changed:
            self.changed.notify_all()
        return self.get(job_id)

    def get(self, job_id: str) -> Job | None:
        rows = self._execute("SELECT * FROM jobs WHERE id = ?", (job_id,))
        return self._job(rows[0]) if rows else None

    def list(self, owner: str | None = None) -> list[Job]:
        # Every talk while there is one shared library; later, one owner's talks.
        rows = self._execute("SELECT * FROM jobs ORDER BY created DESC, rowid DESC")
        return [self._job(r) for r in rows if owner is None or r["owner"] in (None, owner)]

    def find_url(self, url: str) -> Job | None:
        """The newest talk from the same video as `url`, if there is one."""
        key = video_key(url)
        return next((job for job in self.list() if job.is_url and video_key(job.source) == key), None)

    def delete(self, job_id: str) -> None:
        self._execute("DELETE FROM jobs WHERE id = ?", (job_id,))
        for path in (self.talk_dir(job_id), self.upload_dir(job_id)):
            shutil.rmtree(path, ignore_errors=True)
        self.log_path(job_id).unlink(missing_ok=True)

    def requeue(self, job_id: str, options: dict | None = None) -> None:
        """Queue a job again, with new options if given."""
        self._execute("UPDATE jobs SET status = ?, error = NULL, started = NULL, finished = NULL, "
                      "options = COALESCE(?, options) WHERE id = ?",
                      (QUEUED, None if options is None else json.dumps(options), job_id))
        with self.changed:
            self.changed.notify_all()

    def requeue_interrupted(self) -> None:
        """Put jobs that were running when the server stopped back in the queue."""
        self._execute("UPDATE jobs SET status = ?, started = NULL WHERE status = ?", (QUEUED, RUNNING))

    def queue_position(self, job: Job) -> int:
        """How many jobs run before this one (0 when it is next or running)."""
        rows = self._execute("SELECT COUNT(*) FROM jobs WHERE status IN (?, ?) AND (created < ? OR "
                             "(created = ? AND rowid < (SELECT rowid FROM jobs WHERE id = ?)))",
                             (QUEUED, RUNNING, job.created, job.created, job.id))
        return rows[0][0]

    def next_queued(self) -> Job | None:
        rows = self._execute("SELECT * FROM jobs WHERE status = ? ORDER BY created, rowid LIMIT 1", (QUEUED,))
        return self._job(rows[0]) if rows else None

    def start(self, job_id: str) -> None:
        self._execute("UPDATE jobs SET status = ?, started = ? WHERE id = ?", (RUNNING, _now(), job_id))

    def finish(self, job_id: str, error: str | None) -> None:
        title = None
        meta = self.talk_dir(job_id) / "meta.json"
        if meta.exists():
            title = json.loads(meta.read_text(encoding="utf-8")).get("title")
        self._execute("UPDATE jobs SET status = ?, error = ?, title = COALESCE(?, title), finished = ? WHERE id = ?",
                      (FAILED if error else DONE, error, title, _now(), job_id))

    def log_text(self, job_id: str) -> str:
        """A talk's log as it would look in a terminal: progress lines redrawn with `\\r` show only their
        last state."""
        path = self.log_path(job_id)
        if not path.exists():
            return ""
        # Bytes, not read_text: its universal newlines would turn each `\r` into a line break.
        text = path.read_bytes().decode("utf-8", errors="replace").replace("\r\n", "\n")
        return "\n".join(line.rstrip("\r").rsplit("\r", 1)[-1] for line in text.split("\n")).rstrip("\n")

    def log_tail(self, job_id: str, lines: int = 30) -> str:
        return "\n".join(self.log_text(job_id).splitlines()[-lines:])


def split_model(choice: str) -> tuple[str, str | None]:
    """A model choice, `backend` or `backend:model`, as (backend, model or None).

    Only the first colon separates them: model names such as OpenRouter's `...:free` contain colons.
    """
    backend, _, model = choice.partition(":")
    return backend, model or None


def talk_notes_command(library: Library, job: Job, llm: str | None) -> list[str]:
    """The `talk-notes` command line for a job. `llm` is the default model choice (`backend` or
    `backend:model`) for jobs that chose none; None means no LLM: no auto crop, no report."""
    source = str(library.upload_dir(job.id) / job.source) if job.upload else job.source
    opts = job.options
    cmd = [sys.executable, "-m", "talk_notes", source, "--out", str(library.data / "talks"), "--name", job.id,
           "--transcript", "captions" if opts.get("transcript") == "captions" and job.is_url else "whisper"]
    if opts.get("language"):
        cmd += ["--language", opts["language"]]
    if llm:
        # crop_llm None: none of the offered models reads images, so no auto crop.
        no_crop = "crop_llm" in opts and opts["crop_llm"] is None
        flags = [("--llm", "llm")] + ([] if no_crop else [("--crop-llm", "crop_llm")])
        for flag, key in flags:
            backend, model = split_model(opts.get(key) or llm)
            cmd += [flag, backend] + ([f"{flag}-model", model] if model else [])
        if no_crop:
            cmd += ["--crop", "none"]
        if opts.get("report_images") is False:
            cmd.append("--no-report-images")
    else:
        cmd += ["--crop", "none"]
    cmd.append("--report" if llm and opts.get("report") else "--no-report")
    return cmd


class Worker(threading.Thread):
    """Runs queued jobs one at a time, each as a subprocess."""

    def __init__(self, library: Library, command: Callable[[Job], list[str]]):
        super().__init__(daemon=True, name="talk-notes-worker")
        self.library = library
        self.command = command
        self._stop = threading.Event()

    def stop(self) -> None:
        self._stop.set()
        with self.library.changed:
            self.library.changed.notify_all()

    def run(self) -> None:
        self.library.requeue_interrupted()
        while not self._stop.is_set():
            job = self.library.next_queued()
            if job is None:
                with self.library.changed:
                    self.library.changed.wait(timeout=5)
                continue
            self.run_job(job)

    def run_job(self, job: Job) -> None:
        self.library.start(job.id)
        log = self.library.log_path(job.id)
        try:
            # Append, so a talk tried again (or restarted with the server) keeps the log of the earlier run.
            with log.open("a", encoding="utf-8") as out:
                if out.tell():
                    out.write(f"\n--- Run again {_now()[:16].replace('T', ' ')} UTC ---\n")
                    out.flush()
                result = subprocess.run(self.command(job), stdout=out, stderr=subprocess.STDOUT,
                                        stdin=subprocess.DEVNULL, check=False)
            error = None
            if result.returncode != 0:
                last = [line for line in self.library.log_tail(job.id, 20).splitlines() if line.strip()]
                error = last[-1] if last else f"talk-notes exited with {result.returncode}"
        except OSError as e:
            error = f"could not start talk-notes: {e}"
        if job.upload and error is None:
            shutil.rmtree(self.library.upload_dir(job.id), ignore_errors=True)
        self.library.finish(job.id, error)
