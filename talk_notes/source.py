"""Where a talk comes from: a URL that yt-dlp can download, or a local video file.

`open_source(arg)` picks the adapter. Every source provides metadata, audio and video files
(downloaded on first use), captions, and timestamp links. Every failure surfaces as `SourceError`.
"""

import json
import os
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import yt_dlp

from talk_notes.util import ffmpeg_exe, log, media_duration


class SourceError(Exception):
    """The talk cannot be read: not a file or URL, download failed, or no captions."""


@dataclass
class Meta:
    title: str
    id: str | None = None
    url: str | None = None
    channel: str | None = None
    upload_date: str | None = None
    duration: float | None = None
    description: str | None = None


Segment = dict  # {"start": float, "end": float, "text": str}


class Source(Protocol):
    meta: Meta

    def audio(self, media_dir: Path) -> Path:
        """A file with the talk's audio, downloaded into `media_dir` if needed."""
        ...

    def video(self, media_dir: Path, max_height: int) -> Path:
        """A file with the talk's video, downloaded into `media_dir` if needed."""
        ...

    def captions(self, language: str | None) -> list[Segment]:
        """The source's own captions as transcript segments. Raises SourceError if there are none."""
        ...

    def link(self, seconds: float) -> str | None:
        """A URL that opens the talk at `seconds`, or None if the source has none."""
        ...


def open_source(arg: str) -> Source:
    path = Path(arg).expanduser()
    if path.is_file():
        return LocalFileSource(path.resolve())
    if "://" in arg:
        return UrlSource(arg)
    raise SourceError(f"not a file or URL: {arg}")


class LocalFileSource:
    def __init__(self, path: Path):
        self.path = path
        try:
            duration = media_duration(path)
        except ValueError as e:
            raise SourceError(str(e)) from None
        self.meta = Meta(title=path.stem, duration=duration)

    def audio(self, media_dir: Path) -> Path:
        return self.path

    def video(self, media_dir: Path, max_height: int) -> Path:
        return self.path

    def captions(self, language: str | None) -> list[Segment]:
        raise SourceError("local files have no captions; use --transcript whisper")

    def link(self, seconds: float) -> str | None:
        return None


POT_URL_ENV = "TALK_NOTES_POT_URL"


def pot_options() -> dict:
    """yt-dlp options for a bgutil PO token server, if `TALK_NOTES_POT_URL` names one.

    YouTube asks IPs it has flagged to "sign in to confirm you're not a bot"; a PO token from
    bgutil-ytdlp-pot-provider (the `pot` extra, plus its server) often gets past that. The plugin
    finds the server through this extractor argument; without it, it tries 127.0.0.1:4416.
    yt-dlp's default YouTube clients need no PO token, so they never ask for one and fail on a
    flagged IP; `mweb` uses the token, so it is tried after them.
    """
    url = os.environ.get(POT_URL_ENV, "").strip()
    if not url:
        return {}
    return {"extractor_args": {"youtubepot-bgutilhttp": {"base_url": [url]},
                               "youtube": {"player_client": ["default", "mweb"]}}}


class UrlSource:
    """Anything yt-dlp supports. `ydl_factory` is the seam tests use to replace yt-dlp."""

    def __init__(self, url: str, ydl_factory: Callable[[dict], object] | None = None):
        self._ydl_factory = ydl_factory or (lambda opts: yt_dlp.YoutubeDL(opts))
        info = self._run(url, lambda ydl: ydl.extract_info(url, download=False))
        self.url = info.get("webpage_url") or url
        self._extractor = (info.get("extractor_key") or "").lower()
        self.meta = Meta(
            title=info.get("title") or "talk",
            id=info.get("id"),
            url=self.url,
            channel=info.get("channel") or info.get("uploader"),
            upload_date=info.get("upload_date"),
            duration=info.get("duration"),
            description=info.get("description"),
        )

    def _run(self, what: str, action: Callable, **opts):
        # yt-dlp needs a JS runtime for YouTube; it only enables deno by default.
        options = {"js_runtimes": {"deno": {}, "node": {}}, "quiet": True, "no_warnings": True,
                   "noprogress": True, "ffmpeg_location": ffmpeg_exe(), **pot_options(), **opts}
        try:
            with self._ydl_factory(options) as ydl:
                return action(ydl)
        except yt_dlp.utils.DownloadError as e:
            raise SourceError(f"yt-dlp failed for {what}: {e}") from None

    def _download(self, fmt: str, stem: Path) -> Path:
        info = self._run(self.url, lambda ydl: ydl.extract_info(self.url, download=True),
                         format=fmt, outtmpl=f"{stem}.%(ext)s")
        return Path(info["requested_downloads"][0]["filepath"])

    def audio(self, media_dir: Path) -> Path:
        existing = sorted(media_dir.glob("audio.*"))
        if existing:
            return existing[0]
        log("Downloading audio")
        media_dir.mkdir(parents=True, exist_ok=True)
        return self._download("ba[ext=m4a]/ba/b", media_dir / "audio")

    def video(self, media_dir: Path, max_height: int) -> Path:
        existing = sorted(media_dir.glob("video.*"))
        if existing:
            return existing[0]
        log(f"Downloading video (<= {max_height}p, no audio)")
        media_dir.mkdir(parents=True, exist_ok=True)
        # Video-only stream: slides are all we need from it, so no merge step is required.
        return self._download(f"bv*[height<={max_height}][vcodec^=avc1]/bv*[height<={max_height}]/b",
                              media_dir / "video")

    def captions(self, language: str | None) -> list[Segment]:
        """Uploaded captions if present, otherwise auto-generated ones."""
        lang = language or "en"
        log(f"Fetching captions ({lang})")
        with tempfile.TemporaryDirectory() as tmp:
            self._run(self.url, lambda ydl: ydl.download([self.url]),
                      skip_download=True, writesubtitles=True, writeautomaticsub=True,
                      subtitleslangs=[lang, f"{lang}-orig", f"{lang}.*"], subtitlesformat="json3",
                      outtmpl=str(Path(tmp) / "subs"))
            files = sorted(Path(tmp).glob("subs.*.json3"))
            if not files:
                raise SourceError(f"no captions found for language '{lang}'; use --transcript whisper")
            return parse_json3(files[0].read_text(encoding="utf-8"))

    def link(self, seconds: float) -> str | None:
        if self._extractor == "youtube" and "watch?v=" in self.url:
            return f"{self.url}&t={int(seconds)}s"
        return None


def parse_json3(text: str) -> list[Segment]:
    """Transcript segments from yt-dlp's json3 caption format."""
    segments = []
    for ev in json.loads(text).get("events", []):
        content = "".join(s.get("utf8", "") for s in ev.get("segs", [])).replace("\n", " ").strip()
        if not content:
            continue
        start = ev["tStartMs"] / 1000
        segments.append({"start": start, "end": start + ev.get("dDurationMs", 0) / 1000, "text": content})
    return segments
